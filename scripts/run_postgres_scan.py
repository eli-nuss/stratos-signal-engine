#!/usr/bin/env python3
"""
Stratos Signal Engine - Ultra-Optimized Full Market Scan
Uses direct Postgres connection for maximum speed
"""

import sys
import os
import time
import json
import psycopg2
import pandas as pd
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), '..', 'config', '.env'))

from ta_calculator_v2 import TACalculatorV2, CrossSectionalRanker
from ai_filter_v3 import AIFilterV3

# Configuration
POSTGRES_CONN = "postgresql://postgres:stratosbrainpostgresdbpw@db.wfogbaipiqootjrsprde.supabase.co:5432/postgres"
TA_WORKERS = 16  # Parallel workers for TA calculation
AI_WORKERS = 8   # Parallel AI calls
AI_BATCH_SIZE = 15
MIN_PRICE_RECORDS = 100
ATTENTION_THRESHOLD = 15
BATCH_SIZE = 200  # Symbols per SQL batch

calc = TACalculatorV2()
ranker = CrossSectionalRanker()

class Counter:
    def __init__(self):
        self.value = 0
        self.lock = threading.Lock()
    
    def increment(self, n=1):
        with self.lock:
            self.value += n
            return self.value

def log(msg: str):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

def get_postgres_connection():
    return psycopg2.connect(POSTGRES_CONN)

def fetch_all_equity_symbols(conn) -> List[str]:
    """Get all unique equity symbols with sufficient data."""
    cur = conn.cursor()
    cur.execute("""
        SELECT symbol, COUNT(*) as cnt 
        FROM equity_daily_prices 
        GROUP BY symbol 
        HAVING COUNT(*) >= %s
        ORDER BY symbol
    """, (MIN_PRICE_RECORDS,))
    symbols = [row[0] for row in cur.fetchall()]
    cur.close()
    return symbols

def fetch_all_crypto_tokens(conn) -> List[Dict]:
    """Get all crypto tokens."""
    cur = conn.cursor()
    cur.execute("""
        SELECT token_id, symbol, name, coingecko_id 
        FROM tokens 
        WHERE is_active = true
    """)
    tokens = [{'token_id': r[0], 'symbol': r[1], 'name': r[2], 'coingecko_id': r[3]} for r in cur.fetchall()]
    cur.close()
    return tokens

# Global connection pool
_conn_pool = []
_pool_lock = threading.Lock()

def get_pooled_connection():
    """Get a connection from pool or create new one."""
    with _pool_lock:
        if _conn_pool:
            return _conn_pool.pop()
    return psycopg2.connect(POSTGRES_CONN)

def return_connection(conn):
    """Return connection to pool."""
    with _pool_lock:
        if len(_conn_pool) < 4:  # Max 4 pooled connections
            _conn_pool.append(conn)
        else:
            conn.close()

def fetch_equity_batch(symbols: List[str]) -> Dict[str, pd.DataFrame]:
    """Fetch price data for a batch of symbols in ONE query."""
    conn = get_pooled_connection()
    cur = conn.cursor()
    
    # Single query for all symbols in batch
    placeholders = ','.join(['%s'] * len(symbols))
    cur.execute(f"""
        SELECT symbol, date, open, high, low, close, adjusted_close, volume
        FROM equity_daily_prices
        WHERE symbol IN ({placeholders})
        AND date >= CURRENT_DATE - INTERVAL '400 days'
        ORDER BY symbol, date DESC
    """, symbols)
    
    rows = cur.fetchall()
    cur.close()
    return_connection(conn)
    
    # Group by symbol
    data = {}
    for row in rows:
        symbol = row[0]
        if symbol not in data:
            data[symbol] = []
        data[symbol].append({
            'date': row[1],
            'open': float(row[2]) if row[2] else 0,
            'high': float(row[3]) if row[3] else 0,
            'low': float(row[4]) if row[4] else 0,
            'close': float(row[5]) if row[5] else 0,
            'adjusted_close': float(row[6]) if row[6] else 0,
            'volume': float(row[7]) if row[7] else 0,
        })
    
    # Convert to DataFrames
    result = {}
    for symbol, prices in data.items():
        if len(prices) >= MIN_PRICE_RECORDS:
            df = pd.DataFrame(prices)
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').set_index('date')
            result[symbol] = df
    
    return result

def fetch_crypto_batch(token_ids: List[int]) -> Dict[int, pd.DataFrame]:
    """Fetch price data for a batch of crypto tokens in ONE query."""
    conn = get_postgres_connection()
    cur = conn.cursor()
    
    placeholders = ','.join(['%s'] * len(token_ids))
    cur.execute(f"""
        SELECT token_id, obs_date, value_double
        FROM observations
        WHERE token_id IN ({placeholders})
        AND metric_id = 1
        AND obs_date >= CURRENT_DATE - INTERVAL '400 days'
        ORDER BY token_id, obs_date DESC
    """, token_ids)
    
    rows = cur.fetchall()
    cur.close()
    return_connection(conn)
    
    # Group by token_id
    data = {}
    for row in rows:
        token_id = row[0]
        if token_id not in data:
            data[token_id] = []
        if row[2]:  # value_double not null
            data[token_id].append({
                'date': row[1],
                'open': float(row[2]),
                'high': float(row[2]),
                'low': float(row[2]),
                'close': float(row[2]),
                'adjusted_close': float(row[2]),
                'volume': 0,
            })
    
    # Convert to DataFrames
    result = {}
    for token_id, prices in data.items():
        if len(prices) >= MIN_PRICE_RECORDS:
            df = pd.DataFrame(prices)
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').set_index('date')
            result[token_id] = df
    
    return result

def calculate_features(symbol: str, df: pd.DataFrame, asset_type: str = 'equity', extra: Dict = None) -> Dict:
    """Calculate TA features for a single symbol."""
    try:
        features = calc.calculate_all_features(df)
        latest = calc.get_latest_features(features)
        latest['symbol'] = symbol
        latest['asset_type'] = asset_type
        if extra:
            latest.update(extra)
        return latest
    except Exception as e:
        return None

def analyze_batch_with_ai(batch: List[Dict], context: str, ai_filter: AIFilterV3) -> List:
    """Analyze a batch with AI."""
    try:
        results, meta = ai_filter.analyze_candidates(batch, universe_context=context, max_results=len(batch))
        return results
    except Exception as e:
        log(f"AI batch error: {e}")
        return []

def run_postgres_scan():
    """Run the ultra-optimized full market scan."""
    start_time = time.time()
    
    print("=" * 70)
    print("STRATOS SIGNAL ENGINE - ULTRA-OPTIMIZED POSTGRES SCAN")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Config: Direct Postgres, {TA_WORKERS} TA workers, {AI_WORKERS} AI workers")
    print("=" * 70)
    
    conn = get_postgres_connection()
    
    # =========================================================================
    # PHASE 1: GET ALL SYMBOLS
    # =========================================================================
    log("PHASE 1: Getting all symbols")
    
    equity_symbols = fetch_all_equity_symbols(conn)
    crypto_tokens = fetch_all_crypto_tokens(conn)
    
    log(f"Found {len(equity_symbols)} equities + {len(crypto_tokens)} crypto tokens")
    
    conn.close()
    
    # =========================================================================
    # PHASE 2: FETCH ALL DATA IN BATCHES
    # =========================================================================
    log("PHASE 2: Fetching all price data (batch SQL queries)")
    
    all_equity_data = {}
    all_crypto_data = {}
    
    # Fetch equities in batches
    equity_batches = [equity_symbols[i:i+BATCH_SIZE] for i in range(0, len(equity_symbols), BATCH_SIZE)]
    fetch_counter = Counter()
    
    log(f"Fetching {len(equity_symbols)} equities in {len(equity_batches)} batches...")
    
    with ThreadPoolExecutor(max_workers=3) as executor:  # Reduced to avoid connection limits
        futures = {executor.submit(fetch_equity_batch, batch): batch for batch in equity_batches}
        for future in as_completed(futures):
            batch_data = future.result()
            all_equity_data.update(batch_data)
            count = fetch_counter.increment(len(batch_data))
            if count % 1000 == 0 or count == len(equity_symbols):
                log(f"  Fetched {count}/{len(equity_symbols)} equities...")
    
    log(f"Fetched {len(all_equity_data)} equities with sufficient data")
    
    # Fetch crypto in batches
    token_ids = [t['token_id'] for t in crypto_tokens]
    token_map = {t['token_id']: t for t in crypto_tokens}
    crypto_batches = [token_ids[i:i+BATCH_SIZE] for i in range(0, len(token_ids), BATCH_SIZE)]
    
    log(f"Fetching {len(crypto_tokens)} crypto tokens in {len(crypto_batches)} batches...")
    
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(fetch_crypto_batch, batch): batch for batch in crypto_batches}
        for future in as_completed(futures):
            batch_data = future.result()
            for token_id, df in batch_data.items():
                all_crypto_data[token_id] = (token_map[token_id], df)
    
    log(f"Fetched {len(all_crypto_data)} crypto tokens with sufficient data")
    
    fetch_time = time.time() - start_time
    log(f"Data fetch completed in {fetch_time:.1f}s")
    
    # =========================================================================
    # PHASE 3: CALCULATE TA FEATURES IN PARALLEL
    # =========================================================================
    log("PHASE 3: Calculating technical features")
    
    all_features = []
    ta_counter = Counter()
    total_ta = len(all_equity_data) + len(all_crypto_data)
    
    def calc_equity(item):
        symbol, df = item
        result = calculate_features(symbol, df, 'equity')
        count = ta_counter.increment()
        if count % 1000 == 0:
            log(f"  Calculated {count}/{total_ta}...")
        return result
    
    def calc_crypto(item):
        token_id, (token, df) = item
        result = calculate_features(token['symbol'], df, 'crypto', {'token_id': token_id, 'name': token.get('name', '')})
        ta_counter.increment()
        return result
    
    with ThreadPoolExecutor(max_workers=TA_WORKERS) as executor:
        # Equity features
        equity_results = list(executor.map(calc_equity, all_equity_data.items()))
        all_features.extend([r for r in equity_results if r])
        
        # Crypto features
        crypto_results = list(executor.map(calc_crypto, all_crypto_data.items()))
        all_features.extend([r for r in crypto_results if r])
    
    equity_count = len([f for f in all_features if f.get('asset_type') == 'equity'])
    crypto_count = len([f for f in all_features if f.get('asset_type') == 'crypto'])
    log(f"Calculated features: {equity_count} equities + {crypto_count} crypto = {len(all_features)} total")
    
    ta_time = time.time() - start_time - fetch_time
    log(f"TA calculation completed in {ta_time:.1f}s")
    
    # =========================================================================
    # PHASE 4: CROSS-SECTIONAL RANKING
    # =========================================================================
    log("PHASE 4: Adding cross-sectional ranks")
    
    equity_features = [f for f in all_features if f.get('asset_type') == 'equity']
    crypto_features = [f for f in all_features if f.get('asset_type') == 'crypto']
    
    if equity_features:
        equity_features = ranker.calculate_ranks(equity_features)
    if crypto_features:
        crypto_features = ranker.calculate_ranks(crypto_features)
    
    all_features = equity_features + crypto_features
    
    # =========================================================================
    # PHASE 5: FILTER CANDIDATES
    # =========================================================================
    log("PHASE 5: Filtering candidates")
    
    bullish_candidates = [f for f in all_features if f.get('attention_score', 0) >= ATTENTION_THRESHOLD]
    bearish_candidates = [f for f in all_features if f.get('attention_score', 0) <= -ATTENTION_THRESHOLD]
    
    bullish_candidates.sort(key=lambda x: x.get('attention_score', 0), reverse=True)
    bearish_candidates.sort(key=lambda x: x.get('attention_score', 0))
    
    log(f"Bullish candidates: {len(bullish_candidates)}")
    log(f"Bearish candidates: {len(bearish_candidates)}")
    
    # =========================================================================
    # PHASE 6: PARALLEL AI ANALYSIS
    # =========================================================================
    log("PHASE 6: Running AI analysis in parallel")
    
    ai_filter = AIFilterV3(model='gemini-3-flash', verbose=False)
    all_signals = []
    
    # Limit to top candidates
    top_bullish = bullish_candidates[:100]
    top_bearish = bearish_candidates[:50]
    
    bullish_batches = [top_bullish[i:i+AI_BATCH_SIZE] for i in range(0, len(top_bullish), AI_BATCH_SIZE)]
    bearish_batches = [top_bearish[i:i+AI_BATCH_SIZE] for i in range(0, len(top_bearish), AI_BATCH_SIZE)]
    
    total_batches = len(bullish_batches) + len(bearish_batches)
    ai_counter = Counter()
    
    def process_ai_batch(args):
        batch, context = args
        results = analyze_batch_with_ai(batch, context, ai_filter)
        count = ai_counter.increment()
        log(f"  AI batch {count}/{total_batches}: {len(results)} signals")
        return results
    
    log(f"Processing {len(bullish_batches)} bullish + {len(bearish_batches)} bearish batches...")
    
    with ThreadPoolExecutor(max_workers=AI_WORKERS) as executor:
        bullish_args = [(b, "Full Market - Bullish Setups") for b in bullish_batches]
        bearish_args = [(b, "Full Market - Exit Signals") for b in bearish_batches]
        
        all_results = list(executor.map(process_ai_batch, bullish_args + bearish_args))
        
        for result_list in all_results:
            all_signals.extend(result_list)
    
    # =========================================================================
    # RESULTS
    # =========================================================================
    elapsed = time.time() - start_time
    
    print("\n" + "=" * 70)
    print("SCAN COMPLETE")
    print("=" * 70)
    print(f"Duration: {elapsed/60:.1f} minutes ({elapsed:.0f} seconds)")
    print(f"  - Data fetch: {fetch_time:.1f}s")
    print(f"  - TA calculation: {ta_time:.1f}s")
    print(f"  - AI analysis: {elapsed - fetch_time - ta_time:.1f}s")
    print(f"Equities processed: {equity_count}")
    print(f"Crypto processed: {crypto_count}")
    print(f"Total assets: {len(all_features)}")
    print(f"Bullish candidates: {len(bullish_candidates)}")
    print(f"Bearish candidates: {len(bearish_candidates)}")
    print(f"AI signals generated: {len(all_signals)}")
    
    # Print top signals
    print("\n" + "=" * 70)
    print("TOP SIGNALS")
    print("=" * 70)
    
    all_signals.sort(key=lambda x: x.confidence, reverse=True)
    
    for signal in all_signals[:30]:
        direction_icon = "🟢" if signal.direction == "bullish" else "🔴"
        asset_type = next((f.get('asset_type') for f in all_features if f.get('symbol') == signal.symbol), 'equity')
        asset_icon = "🪙" if asset_type == 'crypto' else "📈"
        
        print(f"\n{direction_icon} {asset_icon} {signal.symbol} | {signal.attention_level} | {signal.confidence:.0%}")
        print(f"   Patterns: {', '.join(signal.pattern_labels)}")
        
        if signal.why_now:
            for item in signal.why_now[:2]:
                print(f"   • {item.get('feature')}: {item.get('value')} - {item.get('context', '')[:50]}")
    
    # Save results
    results_file = f"/home/ubuntu/stratos_signal_engine/results/postgres_scan_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    os.makedirs(os.path.dirname(results_file), exist_ok=True)
    
    results_data = {
        'scan_date': datetime.now().isoformat(),
        'duration_minutes': elapsed / 60,
        'fetch_time_seconds': fetch_time,
        'ta_time_seconds': ta_time,
        'equities_processed': equity_count,
        'crypto_processed': crypto_count,
        'total_assets': len(all_features),
        'bullish_candidates': len(bullish_candidates),
        'bearish_candidates': len(bearish_candidates),
        'signals': [
            {
                'symbol': s.symbol,
                'direction': s.direction,
                'attention_level': s.attention_level,
                'confidence': s.confidence,
                'pattern_labels': s.pattern_labels,
                'regime_context': s.regime_context,
                'why_now': s.why_now,
                'entry_triggers': s.entry_triggers,
                'invalidation_triggers': s.invalidation_triggers,
            }
            for s in all_signals
        ]
    }
    
    with open(results_file, 'w') as f:
        json.dump(results_data, f, indent=2)
    
    log(f"Results saved to: {results_file}")
    
    print("\n" + "=" * 70)
    print("SCAN FINISHED SUCCESSFULLY")
    print("=" * 70)

if __name__ == '__main__':
    run_postgres_scan()
