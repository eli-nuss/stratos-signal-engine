"""
Full scan script for Signal Engine v2.
Focuses on top market cap companies.
"""

import os
import sys
import json
import pandas as pd
from datetime import datetime, date
from typing import List, Dict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), '..', 'config', '.env'))

from supabase import create_client
from ta_calculator_v2 import TACalculatorV2, CrossSectionalRanker
from ai_filter_v2 import AIFilterV2

# Top market cap companies (as of Dec 2025)
TOP_MARKET_CAP = [
    # Mega caps ($1T+)
    'AAPL', 'MSFT', 'GOOGL', 'GOOG', 'AMZN', 'NVDA', 'META', 'TSLA', 'BRK-B', 'BRK-A',
    # Large caps ($100B+)
    'LLY', 'V', 'UNH', 'JPM', 'XOM', 'MA', 'JNJ', 'WMT', 'PG', 'HD',
    'AVGO', 'ORCL', 'CVX', 'MRK', 'ABBV', 'COST', 'KO', 'PEP', 'BAC', 'CRM',
    'AMD', 'NFLX', 'TMO', 'MCD', 'CSCO', 'ACN', 'ADBE', 'ABT', 'DHR', 'LIN',
    'WFC', 'CMCSA', 'TXN', 'DIS', 'VZ', 'PM', 'NEE', 'INTC', 'IBM', 'QCOM',
    # High growth / momentum names
    'PLTR', 'COIN', 'MSTR', 'HOOD', 'SQ', 'SHOP', 'SNOW', 'DDOG', 'NET', 'CRWD',
    'ZS', 'PANW', 'OKTA', 'MDB', 'TTD', 'ROKU', 'U', 'RBLX', 'ABNB', 'DASH',
    # Semiconductors
    'ASML', 'TSM', 'AMAT', 'LRCX', 'KLAC', 'MRVL', 'MU', 'ON', 'ADI', 'MCHP',
    # Energy
    'OXY', 'SLB', 'EOG', 'COP', 'PSX', 'VLO', 'MPC', 'HAL', 'DVN', 'FANG',
    # Financials
    'GS', 'MS', 'BLK', 'SCHW', 'C', 'AXP', 'USB', 'PNC', 'TFC', 'COF',
    # Healthcare
    'PFE', 'BMY', 'GILD', 'AMGN', 'VRTX', 'REGN', 'ISRG', 'MDT', 'SYK', 'BSX',
    # Consumer
    'NKE', 'SBUX', 'TGT', 'LOW', 'TJX', 'BKNG', 'MAR', 'CMG', 'YUM', 'ORLY',
    # Industrials
    'CAT', 'DE', 'UNP', 'HON', 'BA', 'RTX', 'LMT', 'GE', 'MMM', 'UPS',
]


def run_full_scan():
    """Run full scan on top market cap companies."""
    
    print("="*70)
    print("STRATOS SIGNAL ENGINE v2 - FULL SCAN")
    print(f"Date: {date.today().isoformat()}")
    print("="*70)
    
    # Connect to Supabase
    url = os.getenv('SUPABASE_URL')
    key = os.getenv('SUPABASE_KEY')
    client = create_client(url, key)
    
    print(f"\n✓ Connected to Supabase")
    
    # Initialize components
    calculator = TACalculatorV2()
    ranker = CrossSectionalRanker()
    
    # Fetch price data for top companies
    print(f"\n1. Fetching price data for {len(TOP_MARKET_CAP)} top market cap companies...")
    
    price_data = {}
    symbols_with_data = []
    symbols_missing = []
    
    for symbol in TOP_MARKET_CAP:
        try:
            result = client.table('equity_daily_prices').select(
                'date, open, high, low, close, volume'
            ).eq('symbol', symbol).order('date', desc=True).limit(300).execute()
            
            if result.data and len(result.data) >= 50:
                df = pd.DataFrame(result.data)
                df['date'] = pd.to_datetime(df['date'])
                df = df.sort_values('date').reset_index(drop=True)
                price_data[symbol] = df
                symbols_with_data.append(symbol)
            else:
                symbols_missing.append(symbol)
                
        except Exception as e:
            symbols_missing.append(symbol)
    
    print(f"   ✓ Found data for {len(symbols_with_data)} symbols")
    print(f"   ✗ Missing data for {len(symbols_missing)} symbols: {symbols_missing[:20]}...")
    
    # Calculate features
    print(f"\n2. Calculating technical features...")
    
    all_features = []
    for symbol, df in price_data.items():
        try:
            df_features = calculator.calculate_all_features(df)
            features = calculator.get_latest_features(df_features)
            features['symbol'] = symbol
            all_features.append(features)
        except Exception as e:
            print(f"   Error with {symbol}: {e}")
    
    print(f"   ✓ Calculated features for {len(all_features)} symbols")
    
    # Add cross-sectional ranks
    print(f"\n3. Adding cross-sectional ranks...")
    all_features = ranker.calculate_ranks(all_features)
    
    # Filter candidates
    print(f"\n4. Filtering candidates...")
    
    # Separate bullish and bearish
    bullish_candidates = [
        f for f in all_features 
        if f.get('attention_score', 0) >= 15
    ]
    bearish_candidates = [
        f for f in all_features 
        if f.get('attention_score', 0) <= -15
    ]
    
    bullish_candidates.sort(key=lambda x: x.get('attention_score', 0), reverse=True)
    bearish_candidates.sort(key=lambda x: x.get('attention_score', 0))
    
    print(f"   Bullish candidates (score >= 15): {len(bullish_candidates)}")
    print(f"   Bearish candidates (score <= -15): {len(bearish_candidates)}")
    
    # Show top candidates
    print(f"\n5. Top Bullish Candidates:")
    print("-"*70)
    for c in bullish_candidates[:10]:
        components = c.get('attention_score_components', {})
        signals = list(components.keys()) if components else []
        print(f"   {c['symbol']:6} | Score: {c.get('attention_score', 0):+6.1f} | "
              f"ROC20: {c.get('roc_20', 0)*100:+5.1f}% | "
              f"Signals: {', '.join(signals)}")
    
    print(f"\n6. Top Bearish Candidates (Exit Warnings):")
    print("-"*70)
    for c in bearish_candidates[:10]:
        components = c.get('attention_score_components', {})
        signals = list(components.keys()) if components else []
        print(f"   {c['symbol']:6} | Score: {c.get('attention_score', 0):+6.1f} | "
              f"ROC20: {c.get('roc_20', 0)*100:+5.1f}% | "
              f"Signals: {', '.join(signals)}")
    
    # AI Analysis
    print(f"\n7. Running AI analysis on top candidates...")
    
    ai_results = []
    try:
        ai_filter = AIFilterV2(model='gemini-3-flash', verbose=False)
        
        # Analyze bullish candidates
        if bullish_candidates:
            print(f"   Analyzing {min(len(bullish_candidates), 15)} bullish candidates...")
            results, metadata = ai_filter.analyze_candidates(
                bullish_candidates[:15],
                universe_context="Top US Equities by Market Cap",
                max_results=10
            )
            ai_results.extend(results)
            print(f"   ✓ AI returned {len(results)} bullish signals "
                  f"(tokens: {metadata.get('tokens_in')}/{metadata.get('tokens_out')}, "
                  f"latency: {metadata.get('latency_ms')}ms)")
        
        # Analyze bearish candidates
        if bearish_candidates:
            print(f"   Analyzing {min(len(bearish_candidates), 10)} bearish candidates...")
            results, metadata = ai_filter.analyze_candidates(
                bearish_candidates[:10],
                universe_context="Top US Equities by Market Cap - Exit Signals",
                max_results=5
            )
            ai_results.extend(results)
            print(f"   ✓ AI returned {len(results)} bearish signals")
            
    except Exception as e:
        print(f"   ✗ AI analysis error: {e}")
    
    # Store results
    print(f"\n8. Storing results to database...")
    
    stored_assets = 0
    stored_technicals = 0
    stored_signals = 0
    
    for features in all_features:
        symbol = features['symbol']
        
        try:
            # Get or create asset
            result = client.table('assets').select('asset_id').eq(
                'symbol', symbol
            ).eq('asset_type', 'equity').execute()
            
            if result.data:
                asset_id = result.data[0]['asset_id']
            else:
                result = client.table('assets').insert({
                    'asset_type': 'equity',
                    'symbol': symbol,
                }).execute()
                asset_id = result.data[0]['asset_id']
                stored_assets += 1
            
            # Store technicals
            technicals_data = {
                'asset_id': asset_id,
                'date': features.get('date', date.today().isoformat()),
                'feature_version': '2.0',
                'calc_version': 'full_scan_v2',
                'close': features.get('close'),
                'return_1d': features.get('return_1d'),
                'return_5d': features.get('return_5d'),
                'return_21d': features.get('return_21d'),
                'roc_20': features.get('roc_20'),
                'droc_20': features.get('droc_20'),
                'roc_z_20': features.get('roc_z_20'),
                'vel_ema_5': features.get('vel_ema_5'),
                'accel_ema_5': features.get('accel_ema_5'),
                'accel_z_20': features.get('accel_z_20'),
                'bb_width_pctile': features.get('bb_width_pctile'),
                'squeeze_flag': features.get('squeeze_flag'),
                'rvol_20': features.get('rvol_20'),
                'dist_52w_high': features.get('dist_52w_high'),
                'dist_52w_low': features.get('dist_52w_low'),
                'trend_regime': features.get('trend_regime'),
                'attention_score': features.get('attention_score'),
                'attention_score_components': json.dumps(features.get('attention_score_components') or {}),
                'cs_rank_attention_score': features.get('cs_rank_attention_score'),
                'cs_rank_roc_20': features.get('cs_rank_roc_20'),
                'cs_unusualness': features.get('cs_unusualness'),
            }
            
            client.table('daily_technicals_v2').upsert(
                technicals_data,
                on_conflict='asset_id,date,feature_version'
            ).execute()
            stored_technicals += 1
            
        except Exception as e:
            print(f"   Error storing {symbol}: {e}")
    
    # Store AI signals
    for ai_result in ai_results:
        try:
            symbol = ai_result.symbol
            
            # Get asset_id
            result = client.table('assets').select('asset_id').eq(
                'symbol', symbol
            ).eq('asset_type', 'equity').execute()
            
            if not result.data:
                continue
                
            asset_id = result.data[0]['asset_id']
            
            # Find features for this symbol
            features = next((f for f in all_features if f['symbol'] == symbol), {})
            
            signal_data = {
                'asset_id': asset_id,
                'signal_type': ai_result.primary_signal,
                'triggered_at': date.today().isoformat(),
                'direction': ai_result.direction,
                'state': 'new',
                'strength': ai_result.conviction,
                'attention_score_at_trigger': ai_result.attention_score,
                'features_at_trigger': json.dumps(features),
                'ai_analysis_json': json.dumps(ai_result.analysis_json),
                'ai_model': ai_result.model,
                'ai_prompt_version': ai_result.prompt_version,
                'ai_tokens_in': ai_result.tokens_in,
                'ai_tokens_out': ai_result.tokens_out,
                'ai_latency_ms': ai_result.latency_ms,
                'ai_conviction': ai_result.conviction,
                'ai_thesis': ai_result.thesis,
                'ai_primary_signal': ai_result.primary_signal,
            }
            
            client.table('daily_signals_v2').upsert(
                signal_data,
                on_conflict='asset_id,signal_type,triggered_at'
            ).execute()
            stored_signals += 1
            
        except Exception as e:
            print(f"   Error storing signal for {ai_result.symbol}: {e}")
    
    print(f"   ✓ Created {stored_assets} new assets")
    print(f"   ✓ Stored {stored_technicals} technicals records")
    print(f"   ✓ Stored {stored_signals} signal records")
    
    # Final summary
    print("\n" + "="*70)
    print("SCAN COMPLETE - SUMMARY")
    print("="*70)
    
    print(f"\nSymbols scanned: {len(all_features)}")
    print(f"Bullish signals: {len(bullish_candidates)}")
    print(f"Bearish signals: {len(bearish_candidates)}")
    print(f"AI signals generated: {len(ai_results)}")
    
    if ai_results:
        print(f"\n{'='*70}")
        print("AI-RANKED SIGNALS")
        print("="*70)
        
        for r in sorted(ai_results, key=lambda x: x.conviction, reverse=True):
            direction_emoji = "🟢" if r.direction == "bullish" else "🔴" if r.direction == "bearish" else "⚪"
            print(f"\n{direction_emoji} {r.symbol} | {r.direction.upper()} | Conviction: {r.conviction:.0%}")
            print(f"   Signal: {r.primary_signal}")
            print(f"   Thesis: {r.thesis}")
    
    return {
        'symbols_scanned': len(all_features),
        'bullish_candidates': len(bullish_candidates),
        'bearish_candidates': len(bearish_candidates),
        'ai_signals': len(ai_results),
        'stored_technicals': stored_technicals,
        'stored_signals': stored_signals,
    }


if __name__ == '__main__':
    run_full_scan()
