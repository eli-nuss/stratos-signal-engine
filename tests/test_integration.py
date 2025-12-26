"""
Integration Test for Stratos Signal Engine

Tests the full pipeline with real data from Supabase.
"""

import sys
import os
sys.path.insert(0, '/home/ubuntu/stratos_signal_engine/src')

from dotenv import load_dotenv
load_dotenv('/home/ubuntu/stratos_signal_engine/config/.env')

import pandas as pd
from datetime import datetime, timedelta

# Test imports
print("Testing imports...")
try:
    from ta_calculator_v2 import TACalculatorV2, calculate_features_for_symbol
    print("✓ ta_calculator_v2")
except Exception as e:
    print(f"✗ ta_calculator_v2: {e}")

try:
    from db_service import DatabaseService, features_to_technicals
    print("✓ db_service")
except Exception as e:
    print(f"✗ db_service: {e}")

try:
    from prompts.ta_agent_system_prompt import get_system_prompt
    print("✓ ta_agent_system_prompt")
except Exception as e:
    print(f"✗ ta_agent_system_prompt: {e}")


def test_database_connection():
    """Test database connection and data retrieval."""
    print("\n" + "=" * 60)
    print("TEST: Database Connection")
    print("=" * 60)
    
    try:
        db = DatabaseService()
        print("✓ Connected to Supabase")
        
        # Get all symbols
        symbols = db.get_all_symbols()
        print(f"✓ Found {len(symbols)} symbols")
        
        if symbols:
            print(f"  Sample symbols: {symbols[:5]}")
        
        return db, symbols
    except Exception as e:
        print(f"✗ Database connection failed: {e}")
        return None, []


def test_price_data_retrieval(db, symbol='AAPL'):
    """Test price data retrieval."""
    print("\n" + "=" * 60)
    print(f"TEST: Price Data Retrieval ({symbol})")
    print("=" * 60)
    
    if db is None:
        print("✗ Skipping - no database connection")
        return None
    
    try:
        prices = db.get_price_history(symbol, limit=300)
        
        if prices.empty:
            print(f"✗ No price data for {symbol}")
            return None
        
        print(f"✓ Retrieved {len(prices)} price records")
        print(f"  Date range: {prices['date'].min()} to {prices['date'].max()}")
        print(f"  Latest close: ${prices['close'].iloc[-1]:.2f}")
        
        return prices
    except Exception as e:
        print(f"✗ Price retrieval failed: {e}")
        return None


def test_ta_calculation(prices_df, symbol='AAPL'):
    """Test technical analysis calculation."""
    print("\n" + "=" * 60)
    print(f"TEST: TA Calculation ({symbol})")
    print("=" * 60)
    
    if prices_df is None or prices_df.empty:
        print("✗ Skipping - no price data")
        return None
    
    try:
        calculator = TACalculatorV2()
        result = calculator.calculate_all_features(prices_df)
        
        print(f"✓ Calculated {len(result.columns)} features")
        
        # Get latest features
        features = calculator.get_latest_features(result)
        
        print(f"\nLatest Features for {symbol}:")
        print(f"  Date: {features.get('date')}")
        print(f"  Close: ${features.get('close', 0):.2f}")
        print(f"  Trend Regime: {features.get('trend_regime')}")
        print(f"  ROC 20: {features.get('roc_20', 0):.2%}" if features.get('roc_20') else "  ROC 20: N/A")
        print(f"  dROC 20: {features.get('droc_20', 0):.4f}" if features.get('droc_20') else "  dROC 20: N/A")
        print(f"  BB Width Pctile: {features.get('bb_width_pctile', 0):.1f}" if features.get('bb_width_pctile') else "  BB Width Pctile: N/A")
        print(f"  Squeeze: {features.get('squeeze_flag')}")
        print(f"  RVOL 20: {features.get('rvol_20', 0):.2f}" if features.get('rvol_20') else "  RVOL 20: N/A")
        print(f"  Attention Score: {features.get('attention_score', 0):.1f}")
        
        # Check for active signals
        signals = calculator.get_active_signals(result)
        if signals:
            print(f"\n  Active Signals:")
            for s in signals:
                print(f"    - {s.signal_type}: {s.direction} ({s.strength:.0%})")
        else:
            print(f"\n  No active signals")
        
        return features
    except Exception as e:
        print(f"✗ TA calculation failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_system_prompt():
    """Test system prompt loading."""
    print("\n" + "=" * 60)
    print("TEST: System Prompt")
    print("=" * 60)
    
    try:
        full_prompt = get_system_prompt(compact=False)
        compact_prompt = get_system_prompt(compact=True)
        
        print(f"✓ Full prompt: {len(full_prompt)} chars")
        print(f"✓ Compact prompt: {len(compact_prompt)} chars")
        print(f"  Compression ratio: {len(compact_prompt)/len(full_prompt):.1%}")
        
        # Check key elements
        key_elements = [
            'Druckenmiller',
            'momentum_inflection',
            'squeeze_release',
            'velocity',
            'acceleration',
            'droc'
        ]
        
        missing = [e for e in key_elements if e.lower() not in full_prompt.lower()]
        if missing:
            print(f"  Warning: Missing elements: {missing}")
        else:
            print(f"  ✓ All key elements present")
        
        return True
    except Exception as e:
        print(f"✗ System prompt failed: {e}")
        return False


def test_multiple_symbols(db, symbols_to_test=None):
    """Test TA calculation on multiple symbols."""
    print("\n" + "=" * 60)
    print("TEST: Multiple Symbol Processing")
    print("=" * 60)
    
    if db is None:
        print("✗ Skipping - no database connection")
        return []
    
    if symbols_to_test is None:
        # Get some symbols from database
        all_symbols = db.get_all_symbols()
        symbols_to_test = all_symbols[:10] if all_symbols else []
    
    if not symbols_to_test:
        print("✗ No symbols to test")
        return []
    
    print(f"Testing {len(symbols_to_test)} symbols...")
    
    results = []
    calculator = TACalculatorV2()
    
    for symbol in symbols_to_test:
        try:
            prices = db.get_price_history(symbol, limit=300)
            if prices.empty:
                continue
            
            df = calculator.calculate_all_features(prices)
            features = calculator.get_latest_features(df)
            features['symbol'] = symbol
            results.append(features)
            
        except Exception as e:
            print(f"  ✗ {symbol}: {e}")
    
    print(f"✓ Processed {len(results)}/{len(symbols_to_test)} symbols")
    
    # Sort by attention score
    results.sort(key=lambda x: x.get('attention_score', 0), reverse=True)
    
    print(f"\nTop 5 by Attention Score:")
    for r in results[:5]:
        score = r.get('attention_score', 0)
        regime = r.get('trend_regime', 'unknown')
        print(f"  {r['symbol']}: {score:.1f} ({regime})")
    
    return results


def run_all_tests():
    """Run all integration tests."""
    print("\n" + "=" * 60)
    print("STRATOS SIGNAL ENGINE - INTEGRATION TESTS")
    print("=" * 60)
    
    # Test database
    db, symbols = test_database_connection()
    
    # Test price retrieval
    test_symbol = symbols[0] if symbols else 'AAPL'
    prices = test_price_data_retrieval(db, test_symbol)
    
    # Test TA calculation
    features = test_ta_calculation(prices, test_symbol)
    
    # Test system prompt
    test_system_prompt()
    
    # Test multiple symbols
    if db and symbols:
        test_multiple_symbols(db, symbols[:10])
    
    print("\n" + "=" * 60)
    print("INTEGRATION TESTS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
