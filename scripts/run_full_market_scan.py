#!/usr/bin/env python3
"""
Stratos Signal Engine - Full Market Scan
Scans ALL equities (8,706) and ALL crypto (500) tokens
Optimized for speed with parallel processing and batching
"""

import sys
import os
import time
import json
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), '..', 'config', '.env'))

from supabase import create_client
from ta_calculator_v2 import TACalculatorV2, CrossSectionalRanker
from ai_filter_v3 import AIFilterV3

# Configuration
EQUITY_BATCH_SIZE = 100  # Symbols per batch for TA calculation
CRYPTO_BATCH_SIZE = 50
AI_BATCH_SIZE = 10  # Candidates per AI call
MIN_PRICE_RECORDS = 100  # Minimum records needed for TA
ATTENTION_THRESHOLD = 15  # Minimum attention score for AI analysis
MAX_WORKERS = 8  # Parallel workers for TA calculation

# Initialize clients
supabase = create_client(
    os.getenv('SUPABASE_URL'),
    os.getenv('SUPABASE_ANON_KEY')
)

calc = TACalculatorV2()
ranker = CrossSectionalRanker()

def log(msg: str):
    """Print with timestamp."""
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

def get_all_equity_symbols() -> List[str]:
    """Get all unique equity symbols from metadata (faster than scanning prices)."""
    log("Fetching equity symbols from metadata...")
    
    # First try metadata table (faster)
    response = supabase.table('equity_metadata').select('symbol').execute()
    if response.data:
        symbols = [r['symbol'] for r in response.data]
        log(f"Found {len(symbols)} symbols from metadata")
        
        # Also get symbols from prices that aren't in metadata
        log("Checking for additional symbols in price data...")
        # Get a sample of recent dates to find active symbols
        price_response = supabase.table('equity_daily_prices').select('symbol').gte('date', '2025-12-01').limit(10000).execute()
        if price_response.data:
            price_symbols = list(set(r['symbol'] for r in price_response.data))
            # Combine both lists
            all_symbols = list(set(symbols + price_symbols))
            log(f"Total unique symbols: {len(all_symbols)}")
            return all_symbols
        return symbols
    
    # Fallback: sample from prices
    log("Using fallback method...")
    response = supabase.table('equity_daily_prices').select('symbol').gte('date', '2025-12-01').limit(10000).execute()
    if response.data:
        symbols = list(set(r['symbol'] for r in response.data))
        log(f"Found {len(symbols)} symbols from recent prices")
        return symbols
    
    return []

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
        # Get price_usd metric observations
        response = supabase.table('observations').select(
            'obs_date, value_double'
        ).eq('token_id', token['token_id']).eq('metric_id', 1).order('obs_date', desc=True).limit(300).execute()
        
        if response.data:
            # Convert to OHLC format (using close only for crypto)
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
                        'volume': 0  # Volume not available in this format
                    })
            return token, prices
        return token, []
    except Exception as e:
        return token, []

def calculate_features_batch(symbols_data: List[Tuple[str, List[Dict]]]) -> List[Dict]:
    """Calculate TA features for a batch of symbols."""
    results = []
    for symbol, prices in symbols_data:
        if len(prices) < MIN_PRICE_RECORDS:
            continue
        try:
            df = calc.prepare_dataframe(prices)
            features = calc.calculate_all(df)
            latest = calc.get_latest_features(features)
            latest['symbol'] = symbol
            latest['asset_type'] = 'equity'
            results.append(latest)
        except Exception as e:
            continue
    return results

def calculate_crypto_features_batch(tokens_data: List[Tuple[Dict, List[Dict]]]) -> List[Dict]:
    """Calculate TA features for a batch of crypto tokens."""
    results = []
    for token, prices in tokens_data:
        if len(prices) < MIN_PRICE_RECORDS:
            continue
        try:
            df = calc.prepare_dataframe(prices)
            features = calc.calculate_all(df)
            latest = calc.get_latest_features(features)
            latest['symbol'] = token['symbol']
            latest['name'] = token.get('name', '')
            latest['asset_type'] = 'crypto'
            latest['token_id'] = token['token_id']
            results.append(latest)
        except Exception as e:
            continue
    return results

def run_full_scan():
    """Run the full market scan."""
    start_time = time.time()
    
    print("=" * 70)
    print("STRATOS SIGNAL ENGINE - FULL MARKET SCAN")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("Target: ALL Equities (~8,700) + ALL Crypto (500)")
    print("=" * 70)
    
    all_features = []
    
    # =========================================================================
    # PHASE 1: EQUITIES
    # =========================================================================
    log("PHASE 1: Processing Equities")
    
    # Get all symbols
    equity_symbols = get_all_equity_symbols()
    
    # Fetch prices in parallel
    log(f"Fetching price data for {len(equity_symbols)} equities...")
    equity_prices = {}
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(fetch_equity_prices, sym): sym for sym in equity_symbols}
        completed = 0
        for future in as_completed(futures):
            symbol, prices = future.result()
            if prices and len(prices) >= MIN_PRICE_RECORDS:
                equity_prices[symbol] = prices
            completed += 1
            if completed % 500 == 0:
                log(f"  Fetched {completed}/{len(equity_symbols)} equities...")
    
    log(f"Fetched prices for {len(equity_prices)} equities with sufficient data")
    
    # Calculate TA features in batches
    log("Calculating technical features...")
    symbols_list = list(equity_prices.items())
    
    for i in range(0, len(symbols_list), EQUITY_BATCH_SIZE):
        batch = symbols_list[i:i + EQUITY_BATCH_SIZE]
        batch_features = calculate_features_batch(batch)
        all_features.extend(batch_features)
        if (i + EQUITY_BATCH_SIZE) % 500 == 0 or i + EQUITY_BATCH_SIZE >= len(symbols_list):
            log(f"  Processed {min(i + EQUITY_BATCH_SIZE, len(symbols_list))}/{len(symbols_list)} equities...")
    
    equity_count = len([f for f in all_features if f.get('asset_type') == 'equity'])
    log(f"Calculated features for {equity_count} equities")
    
    # =========================================================================
    # PHASE 2: CRYPTO
    # =========================================================================
    log("PHASE 2: Processing Crypto")
    
    crypto_tokens = get_all_crypto_tokens()
    
    # Fetch prices in parallel
    log(f"Fetching price data for {len(crypto_tokens)} crypto tokens...")
    crypto_prices = []
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(fetch_crypto_prices, token): token['symbol'] for token in crypto_tokens}
        completed = 0
        for future in as_completed(futures):
            token, prices = future.result()
            if prices and len(prices) >= MIN_PRICE_RECORDS:
                crypto_prices.append((token, prices))
            completed += 1
            if completed % 100 == 0:
                log(f"  Fetched {completed}/{len(crypto_tokens)} crypto tokens...")
    
    log(f"Fetched prices for {len(crypto_prices)} crypto tokens with sufficient data")
    
    # Calculate TA features
    log("Calculating crypto technical features...")
    for i in range(0, len(crypto_prices), CRYPTO_BATCH_SIZE):
        batch = crypto_prices[i:i + CRYPTO_BATCH_SIZE]
        batch_features = calculate_crypto_features_batch(batch)
        all_features.extend(batch_features)
    
    crypto_count = len([f for f in all_features if f.get('asset_type') == 'crypto'])
    log(f"Calculated features for {crypto_count} crypto tokens")
    
    # =========================================================================
    # PHASE 3: CROSS-SECTIONAL RANKING
    # =========================================================================
    log("PHASE 3: Adding cross-sectional ranks")
    
    # Rank equities separately from crypto
    equity_features = [f for f in all_features if f.get('asset_type') == 'equity']
    crypto_features = [f for f in all_features if f.get('asset_type') == 'crypto']
    
    if equity_features:
        equity_features = ranker.add_cross_sectional_ranks(equity_features)
    if crypto_features:
        crypto_features = ranker.add_cross_sectional_ranks(crypto_features)
    
    all_features = equity_features + crypto_features
    log(f"Total features calculated: {len(all_features)}")
    
    # =========================================================================
    # PHASE 4: FILTER CANDIDATES
    # =========================================================================
    log("PHASE 4: Filtering candidates for AI analysis")
    
    bullish_candidates = [f for f in all_features if f.get('attention_score', 0) >= ATTENTION_THRESHOLD]
    bearish_candidates = [f for f in all_features if f.get('attention_score', 0) <= -ATTENTION_THRESHOLD]
    
    # Sort by attention score
    bullish_candidates.sort(key=lambda x: x.get('attention_score', 0), reverse=True)
    bearish_candidates.sort(key=lambda x: x.get('attention_score', 0))
    
    log(f"Bullish candidates: {len(bullish_candidates)}")
    log(f"Bearish candidates: {len(bearish_candidates)}")
    
    # =========================================================================
    # PHASE 5: AI ANALYSIS
    # =========================================================================
    log("PHASE 5: Running AI analysis")
    
    ai_filter = AIFilterV3(model='gemini-3-flash', verbose=True)
    all_signals = []
    
    # Process bullish candidates
    if bullish_candidates:
        log(f"Analyzing {len(bullish_candidates)} bullish candidates...")
        for i in range(0, len(bullish_candidates), AI_BATCH_SIZE):
            batch = bullish_candidates[i:i + AI_BATCH_SIZE]
            try:
                results, meta = ai_filter.analyze_candidates(
                    batch, 
                    universe_context="Full Market - Bullish Setups",
                    max_results=len(batch)
                )
                all_signals.extend(results)
                log(f"  Batch {i//AI_BATCH_SIZE + 1}: {len(results)} signals")
            except Exception as e:
                log(f"  Batch {i//AI_BATCH_SIZE + 1} error: {e}")
    
    # Process bearish candidates (top 50 only to save time)
    if bearish_candidates:
        top_bearish = bearish_candidates[:50]
        log(f"Analyzing {len(top_bearish)} bearish candidates (top 50)...")
        for i in range(0, len(top_bearish), AI_BATCH_SIZE):
            batch = top_bearish[i:i + AI_BATCH_SIZE]
            try:
                results, meta = ai_filter.analyze_candidates(
                    batch,
                    universe_context="Full Market - Exit Signals",
                    max_results=len(batch)
                )
                all_signals.extend(results)
                log(f"  Batch {i//AI_BATCH_SIZE + 1}: {len(results)} signals")
            except Exception as e:
                log(f"  Batch {i//AI_BATCH_SIZE + 1} error: {e}")
    
    # =========================================================================
    # PHASE 6: RESULTS
    # =========================================================================
    elapsed = time.time() - start_time
    
    print("\n" + "=" * 70)
    print("SCAN COMPLETE")
    print("=" * 70)
    print(f"Duration: {elapsed/60:.1f} minutes")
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
    
    # Sort by confidence
    all_signals.sort(key=lambda x: x.confidence, reverse=True)
    
    for signal in all_signals[:30]:
        direction_icon = "🟢" if signal.direction == "bullish" else "🔴"
        asset_type = "📈" if any(f.get('symbol') == signal.symbol and f.get('asset_type') == 'equity' for f in all_features) else "🪙"
        
        print(f"\n{direction_icon} {asset_type} {signal.symbol} | {signal.attention_level} | {signal.confidence:.0%}")
        print(f"   Patterns: {', '.join(signal.pattern_labels)}")
        print(f"   Direction: {signal.direction} | Regime: {signal.regime_context}")
        
        if signal.why_now:
            print("   WHY NOW:")
            for item in signal.why_now[:3]:
                print(f"   • {item.get('feature')}: {item.get('value')} - {item.get('context', '')[:60]}")
        
        if signal.entry_triggers:
            print("   ENTRY:")
            for trigger in signal.entry_triggers[:2]:
                print(f"   → {trigger[:80]}")
        
        if signal.invalidation_triggers:
            print("   INVALIDATION:")
            for trigger in signal.invalidation_triggers[:2]:
                print(f"   ✗ {trigger[:80]}")
    
    # Save results to file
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
                'next_1_3_day_watchlist': s.next_1_3_day_watchlist,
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
    run_full_scan()
