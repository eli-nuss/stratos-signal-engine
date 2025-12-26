#!/usr/bin/env python3
"""
Stratos Signal Engine - Optimized Full Market Scan
Uses high parallelism for both data fetching and AI analysis
"""

import sys
import os
import time
import json
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Tuple
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), '..', 'config', '.env'))

from supabase import create_client
from ta_calculator_v2 import TACalculatorV2, CrossSectionalRanker
from ai_filter_v3 import AIFilterV3

# Configuration - Optimized for speed
FETCH_WORKERS = 20  # Parallel workers for data fetching
TA_WORKERS = 8  # Parallel workers for TA calculation
AI_WORKERS = 5  # Parallel AI calls (stay under 1000 RPM)
AI_BATCH_SIZE = 15  # Candidates per AI call
MIN_PRICE_RECORDS = 100
ATTENTION_THRESHOLD = 15

# Initialize clients
supabase = create_client(
    os.getenv('SUPABASE_URL'),
    os.getenv('SUPABASE_ANON_KEY')
)

calc = TACalculatorV2()
ranker = CrossSectionalRanker()

# Thread-safe counter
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

def get_all_equity_symbols() -> List[str]:
    """Get all unique equity symbols."""
    log("Fetching equity symbols...")
    
    # Get from metadata
    response = supabase.table('equity_metadata').select('symbol').execute()
    symbols = [r['symbol'] for r in response.data] if response.data else []
    log(f"Found {len(symbols)} symbols from metadata")
    
    # Get additional from recent prices
    price_response = supabase.table('equity_daily_prices').select('symbol').gte('date', '2025-12-01').limit(10000).execute()
    if price_response.data:
        price_symbols = list(set(r['symbol'] for r in price_response.data))
        all_symbols = list(set(symbols + price_symbols))
        log(f"Total unique symbols: {len(all_symbols)}")
        return all_symbols
    
    return symbols

def get_all_crypto_tokens() -> List[Dict]:
    """Get all crypto tokens."""
    log("Fetching crypto tokens...")
    response = supabase.table('tokens').select('token_id, symbol, name, coingecko_id').eq('is_active', True).execute()
    tokens = response.data if response.data else []
    log(f"Found {len(tokens)} crypto tokens")
    return tokens

def fetch_equity_prices(symbol: str) -> Tuple[str, List[Dict]]:
    """Fetch price data for a single equity symbol."""
    try:
        response = supabase.table('equity_daily_prices').select(
            'date, open, high, low, close, adjusted_close, volume'
        ).eq('symbol', symbol).order('date', desc=True).limit(300).execute()
        return symbol, response.data if response.data else []
    except Exception as e:
        return symbol, []

def fetch_crypto_prices(token: Dict) -> Tuple[Dict, List[Dict]]:
    """Fetch price data for a single crypto token."""
    try:
        response = supabase.table('observations').select(
            'obs_date, value_double'
        ).eq('token_id', token['token_id']).eq('metric_id', 1).order('obs_date', desc=True).limit(300).execute()
        
        if response.data:
            prices = []
            for r in response.data:
                if r['value_double']:
                    prices.append({
                        'date': r['obs_date'],
                        'open': r['value_double'],
                        'high': r['value_double'],
                        'low': r['value_double'],
                        'close': r['value_double'],
                        'adjusted_close': r['value_double'],
                        'volume': 0
                    })
            return token, prices
        return token, []
    except Exception as e:
        return token, []

def calculate_features(symbol: str, prices: List[Dict], asset_type: str = 'equity', extra: Dict = None) -> Dict:
    """Calculate TA features for a single symbol."""
    if len(prices) < MIN_PRICE_RECORDS:
        return None
    try:
        import pandas as pd
        # Convert to DataFrame
        df = pd.DataFrame(prices)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').set_index('date')
        # Convert numeric columns
        for col in ['open', 'high', 'low', 'close', 'adjusted_close', 'volume']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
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
        results, meta = ai_filter.analyze_candidates(
            batch,
            universe_context=context,
            max_results=len(batch)
        )
        return results
    except Exception as e:
        log(f"AI batch error: {e}")
        return []

def run_optimized_scan():
    """Run the optimized full market scan."""
    start_time = time.time()
    
    print("=" * 70)
    print("STRATOS SIGNAL ENGINE - OPTIMIZED FULL MARKET SCAN")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Config: {FETCH_WORKERS} fetch workers, {AI_WORKERS} AI workers, {AI_BATCH_SIZE} per AI batch")
    print("=" * 70)
    
    all_features = []
    
    # =========================================================================
    # PHASE 1: FETCH ALL DATA IN PARALLEL
    # =========================================================================
    log("PHASE 1: Fetching all price data in parallel")
    
    equity_symbols = get_all_equity_symbols()
    crypto_tokens = get_all_crypto_tokens()
    
    equity_data = {}
    crypto_data = []
    
    fetch_counter = Counter()
    total_to_fetch = len(equity_symbols) + len(crypto_tokens)
    
    def fetch_with_progress_equity(symbol):
        result = fetch_equity_prices(symbol)
        count = fetch_counter.increment()
        if count % 500 == 0:
            log(f"  Fetched {count}/{total_to_fetch}...")
        return result
    
    def fetch_with_progress_crypto(token):
        result = fetch_crypto_prices(token)
        fetch_counter.increment()
        return result
    
    log(f"Fetching {len(equity_symbols)} equities + {len(crypto_tokens)} crypto tokens...")
    
    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as executor:
        # Submit all equity fetches
        equity_futures = {executor.submit(fetch_with_progress_equity, sym): sym for sym in equity_symbols}
        # Submit all crypto fetches
        crypto_futures = {executor.submit(fetch_with_progress_crypto, token): token for token in crypto_tokens}
        
        # Collect equity results
        for future in as_completed(equity_futures):
            symbol, prices = future.result()
            if prices and len(prices) >= MIN_PRICE_RECORDS:
                equity_data[symbol] = prices
        
        # Collect crypto results
        for future in as_completed(crypto_futures):
            token, prices = future.result()
            if prices and len(prices) >= MIN_PRICE_RECORDS:
                crypto_data.append((token, prices))
    
    log(f"Fetched {len(equity_data)} equities + {len(crypto_data)} crypto with sufficient data")
    
    # =========================================================================
    # PHASE 2: CALCULATE TA FEATURES IN PARALLEL
    # =========================================================================
    log("PHASE 2: Calculating technical features")
    
    ta_counter = Counter()
    total_ta = len(equity_data) + len(crypto_data)
    
    def calc_equity_features(item):
        symbol, prices = item
        result = calculate_features(symbol, prices, 'equity')
        count = ta_counter.increment()
        if count % 500 == 0:
            log(f"  Calculated {count}/{total_ta}...")
        return result
    
    def calc_crypto_features(item):
        token, prices = item
        result = calculate_features(
            token['symbol'], 
            prices, 
            'crypto',
            {'token_id': token['token_id'], 'name': token.get('name', '')}
        )
        ta_counter.increment()
        return result
    
    with ThreadPoolExecutor(max_workers=TA_WORKERS) as executor:
        # Calculate equity features
        equity_results = list(executor.map(calc_equity_features, equity_data.items()))
        all_features.extend([r for r in equity_results if r])
        
        # Calculate crypto features
        crypto_results = list(executor.map(calc_crypto_features, crypto_data))
        all_features.extend([r for r in crypto_results if r])
    
    equity_count = len([f for f in all_features if f.get('asset_type') == 'equity'])
    crypto_count = len([f for f in all_features if f.get('asset_type') == 'crypto'])
    log(f"Calculated features: {equity_count} equities + {crypto_count} crypto = {len(all_features)} total")
    
    # =========================================================================
    # PHASE 3: CROSS-SECTIONAL RANKING
    # =========================================================================
    log("PHASE 3: Adding cross-sectional ranks")
    
    equity_features = [f for f in all_features if f.get('asset_type') == 'equity']
    crypto_features = [f for f in all_features if f.get('asset_type') == 'crypto']
    
    if equity_features:
        equity_features = ranker.add_cross_sectional_ranks(equity_features)
    if crypto_features:
        crypto_features = ranker.add_cross_sectional_ranks(crypto_features)
    
    all_features = equity_features + crypto_features
    
    # =========================================================================
    # PHASE 4: FILTER CANDIDATES
    # =========================================================================
    log("PHASE 4: Filtering candidates")
    
    bullish_candidates = [f for f in all_features if f.get('attention_score', 0) >= ATTENTION_THRESHOLD]
    bearish_candidates = [f for f in all_features if f.get('attention_score', 0) <= -ATTENTION_THRESHOLD]
    
    bullish_candidates.sort(key=lambda x: x.get('attention_score', 0), reverse=True)
    bearish_candidates.sort(key=lambda x: x.get('attention_score', 0))
    
    log(f"Bullish candidates: {len(bullish_candidates)}")
    log(f"Bearish candidates: {len(bearish_candidates)}")
    
    # =========================================================================
    # PHASE 5: PARALLEL AI ANALYSIS
    # =========================================================================
    log("PHASE 5: Running AI analysis in parallel")
    
    ai_filter = AIFilterV3(model='gemini-3-flash', verbose=False)
    all_signals = []
    
    # Prepare batches
    bullish_batches = [bullish_candidates[i:i+AI_BATCH_SIZE] for i in range(0, len(bullish_candidates), AI_BATCH_SIZE)]
    bearish_batches = [bearish_candidates[i:i+AI_BATCH_SIZE] for i in range(0, min(len(bearish_candidates), 100), AI_BATCH_SIZE)]
    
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
        # Submit all batches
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
        asset_type_icon = "🪙" if any(f.get('symbol') == signal.symbol and f.get('asset_type') == 'crypto' for f in all_features) else "📈"
        
        print(f"\n{direction_icon} {asset_type_icon} {signal.symbol} | {signal.attention_level} | {signal.confidence:.0%}")
        print(f"   Patterns: {', '.join(signal.pattern_labels)}")
        
        if signal.why_now:
            for item in signal.why_now[:2]:
                print(f"   • {item.get('feature')}: {item.get('value')} - {item.get('context', '')[:50]}")
        
        if signal.entry_triggers:
            print(f"   ENTRY: {signal.entry_triggers[0][:70]}...")
    
    # Save results
    results_file = f"/home/ubuntu/stratos_signal_engine/results/full_scan_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    os.makedirs(os.path.dirname(results_file), exist_ok=True)
    
    results_data = {
        'scan_date': datetime.now().isoformat(),
        'duration_minutes': elapsed / 60,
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
    run_optimized_scan()
