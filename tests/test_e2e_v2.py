"""
End-to-end test for Signal Engine v2 with real Supabase data.
"""

import os
import sys
import json
import pandas as pd
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), '..', 'config', '.env'))

from supabase import create_client


def run_e2e_test():
    """Run end-to-end test with real data."""
    
    print("="*60)
    print("STRATOS SIGNAL ENGINE v2 - E2E TEST")
    print("="*60)
    
    # Connect to Supabase
    url = os.getenv('SUPABASE_URL')
    key = os.getenv('SUPABASE_KEY')
    client = create_client(url, key)
    
    print(f"\n1. Connected to Supabase: {url[:40]}...")
    
    # Check new tables exist
    print("\n2. Checking v2 tables...")
    try:
        result = client.table('assets').select('asset_id').limit(1).execute()
        print("   ✓ assets table exists")
    except Exception as e:
        print(f"   ✗ assets table error: {e}")
        return
    
    try:
        result = client.table('daily_technicals_v2').select('id').limit(1).execute()
        print("   ✓ daily_technicals_v2 table exists")
    except Exception as e:
        print(f"   ✗ daily_technicals_v2 table error: {e}")
        return
    
    try:
        result = client.table('daily_signals_v2').select('id').limit(1).execute()
        print("   ✓ daily_signals_v2 table exists")
    except Exception as e:
        print(f"   ✗ daily_signals_v2 table error: {e}")
        return
    
    # Get some symbols with price data
    print("\n3. Fetching symbols with price data...")
    # Get symbols from metadata that have price data
    result = client.table('equity_metadata').select('symbol').limit(100).execute()
    all_symbols = [r['symbol'] for r in result.data]
    
    # Filter to symbols with price data
    symbols = []
    for symbol in all_symbols[:50]:
        result = client.table('equity_daily_prices').select('symbol').eq('symbol', symbol).limit(1).execute()
        if result.data:
            symbols.append(symbol)
        if len(symbols) >= 30:
            break
    print(f"   Found {len(symbols)} symbols to test: {symbols[:5]}...")
    
    # Import TA calculator
    from ta_calculator_v2 import TACalculatorV2, CrossSectionalRanker
    
    calculator = TACalculatorV2()
    ranker = CrossSectionalRanker()
    
    print("\n4. Calculating features for test symbols...")
    all_features = []
    
    for symbol in symbols:
        try:
            # Fetch price data
            result = client.table('equity_daily_prices').select(
                'date, open, high, low, close, volume'
            ).eq('symbol', symbol).order('date', desc=True).limit(300).execute()
            
            if len(result.data) < 50:
                continue
            
            df = pd.DataFrame(result.data)
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').reset_index(drop=True)
            
            # Calculate features
            df_features = calculator.calculate_all_features(df)
            features = calculator.get_latest_features(df_features)
            features['symbol'] = symbol
            all_features.append(features)
            
        except Exception as e:
            print(f"   Error with {symbol}: {e}")
    
    print(f"   Calculated features for {len(all_features)} symbols")
    
    # Add cross-sectional ranks
    print("\n5. Adding cross-sectional ranks...")
    all_features = ranker.calculate_ranks(all_features)
    
    # Filter by attention score
    candidates = [f for f in all_features if abs(f.get('attention_score', 0)) >= 10]
    candidates.sort(key=lambda x: abs(x.get('attention_score', 0)), reverse=True)
    
    print(f"   Found {len(candidates)} candidates with attention score >= 10")
    
    # Show top candidates
    print("\n6. Top candidates by attention score:")
    for c in candidates[:5]:
        print(f"   {c['symbol']}: score={c.get('attention_score', 0):.1f}, "
              f"cs_rank={c.get('cs_rank_attention_score', 'N/A')}, "
              f"components={c.get('attention_score_components', {})}")
    
    # Test AI filter
    print("\n7. Testing AI filter with Gemini 3 Flash...")
    try:
        from ai_filter_v2 import AIFilterV2
        
        ai_filter = AIFilterV2(model='gemini-3-flash', verbose=True)
        
        if candidates:
            results, metadata = ai_filter.analyze_candidates(
                candidates[:10],
                universe_context="US Equities",
                max_results=5
            )
            
            print(f"\n   AI Metadata:")
            print(f"   - Model: {metadata.get('model')}")
            print(f"   - Tokens: {metadata.get('tokens_in')}/{metadata.get('tokens_out')}")
            print(f"   - Latency: {metadata.get('latency_ms')}ms")
            
            print(f"\n   AI Results ({len(results)}):")
            for r in results:
                print(f"   {r.symbol}: {r.direction} ({r.conviction:.0%}) - {r.primary_signal}")
                print(f"      Thesis: {r.thesis}")
        else:
            print("   No candidates to analyze")
            
    except Exception as e:
        print(f"   AI filter error: {e}")
    
    # Test storing to new tables
    print("\n8. Testing storage to v2 tables...")
    
    if all_features:
        test_feature = all_features[0]
        symbol = test_feature['symbol']
        
        # Create asset
        try:
            # Check if asset exists
            result = client.table('assets').select('asset_id').eq(
                'symbol', symbol
            ).eq('asset_type', 'equity').execute()
            
            if result.data:
                asset_id = result.data[0]['asset_id']
                print(f"   Asset {symbol} already exists with id={asset_id}")
            else:
                # Insert new asset
                result = client.table('assets').insert({
                    'asset_type': 'equity',
                    'symbol': symbol,
                    'name': symbol
                }).execute()
                asset_id = result.data[0]['asset_id']
                print(f"   ✓ Created asset {symbol} with id={asset_id}")
            
            # Store technicals
            technicals_data = {
                'asset_id': asset_id,
                'date': test_feature.get('date', datetime.now().date().isoformat()),
                'feature_version': '2.0',
                'calc_version': 'test_e2e_v2',
                'close': test_feature.get('close'),
                'return_1d': test_feature.get('return_1d'),
                'return_5d': test_feature.get('return_5d'),
                'roc_20': test_feature.get('roc_20'),
                'droc_20': test_feature.get('droc_20'),
                'attention_score': test_feature.get('attention_score'),
                'attention_score_components': json.dumps(test_feature.get('attention_score_components') or {}),
                'cs_rank_attention_score': test_feature.get('cs_rank_attention_score'),
                'cs_unusualness': test_feature.get('cs_unusualness'),
            }
            
            # Use upsert
            result = client.table('daily_technicals_v2').upsert(
                technicals_data,
                on_conflict='asset_id,date,feature_version'
            ).execute()
            print(f"   ✓ Stored technicals for {symbol}")
            
        except Exception as e:
            print(f"   Storage error: {e}")
    
    print("\n" + "="*60)
    print("E2E TEST COMPLETE")
    print("="*60)


if __name__ == '__main__':
    run_e2e_test()
