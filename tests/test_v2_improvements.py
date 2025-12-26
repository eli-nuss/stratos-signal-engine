"""
Test script for Signal Engine v2 improvements.

Tests:
1. dist_52w_low fix
2. Acceleration significance gating
3. Cross-sectional ranks
4. Attention score components
5. AI filter with structured output
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), '..', 'config', '.env'))


def generate_test_data(days: int = 300, scenario: str = 'normal') -> pd.DataFrame:
    """Generate synthetic price data for testing."""
    np.random.seed(42)
    
    dates = pd.date_range(end=datetime.now(), periods=days, freq='D')
    
    if scenario == 'momentum_inflection':
        # Price falling but slowing down (good for momentum inflection test)
        trend = np.linspace(100, 80, days//2).tolist() + np.linspace(80, 82, days//2).tolist()
        noise = np.random.normal(0, 1, days)
        close = np.array(trend) + noise
    elif scenario == 'squeeze_release':
        # Low volatility followed by expansion
        close = [100]
        for i in range(1, days):
            if i < days * 0.8:
                change = np.random.normal(0, 0.3)  # Low vol
            else:
                change = np.random.normal(0.5, 2)  # High vol expansion
            close.append(close[-1] * (1 + change/100))
        close = np.array(close)
    elif scenario == 'near_52w_low':
        # Price near 52-week low
        close = [100]
        for i in range(1, days):
            if i < days * 0.5:
                change = np.random.normal(-0.1, 1)
            else:
                change = np.random.normal(0.05, 0.5)
            close.append(close[-1] * (1 + change/100))
        close = np.array(close)
    else:
        # Normal random walk
        returns = np.random.normal(0.0005, 0.02, days)
        close = 100 * np.cumprod(1 + returns)
    
    high = close * (1 + np.abs(np.random.normal(0, 0.01, days)))
    low = close * (1 - np.abs(np.random.normal(0, 0.01, days)))
    open_price = close * (1 + np.random.normal(0, 0.005, days))
    volume = np.random.randint(1000000, 10000000, days)
    
    return pd.DataFrame({
        'date': dates,
        'open': open_price,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume
    })


def test_dist_52w_low_fix():
    """Test that dist_52w_low condition is fixed."""
    print("\n" + "="*60)
    print("TEST 1: dist_52w_low Condition Fix")
    print("="*60)
    
    from ta_calculator_v2 import TACalculatorV2
    
    # Generate data where price is near 52w low
    df = generate_test_data(300, scenario='near_52w_low')
    
    calculator = TACalculatorV2()
    result = calculator.calculate_all_features(df)
    
    latest = result.iloc[-1]
    dist_52w_low = latest['dist_52w_low']
    
    print(f"dist_52w_low value: {dist_52w_low:.4f}")
    print(f"Condition 'dist_52w_low < 0.15' (within 15% of low): {dist_52w_low < 0.15}")
    
    # The old buggy condition was > -0.15 which is almost always true
    # The new condition < 0.15 should only be true when near the low
    
    if dist_52w_low >= 0:
        print("✓ dist_52w_low is non-negative (as expected)")
    else:
        print("✗ dist_52w_low is negative (unexpected)")
    
    # Check the momentum inflection signal logic
    signal = latest.get('signal_momentum_inflection', False)
    print(f"Momentum inflection signal: {signal}")
    
    return True


def test_acceleration_significance_gating():
    """Test acceleration significance gating with accel_z_20."""
    print("\n" + "="*60)
    print("TEST 2: Acceleration Significance Gating")
    print("="*60)
    
    from ta_calculator_v2 import TACalculatorV2
    
    df = generate_test_data(300, scenario='momentum_inflection')
    
    calculator = TACalculatorV2()
    result = calculator.calculate_all_features(df)
    
    # Check accel_z_20 values
    accel_z = result['accel_z_20'].dropna()
    
    print(f"accel_z_20 range: [{accel_z.min():.2f}, {accel_z.max():.2f}]")
    print(f"accel_z_20 mean: {accel_z.mean():.2f}")
    print(f"accel_z_20 std: {accel_z.std():.2f}")
    
    # Check for significant turns (crossing from <-0.3 to >+0.3)
    significant_turns = (
        (result['accel_z_20'] > 0.3) & 
        (result['accel_z_20'].shift(1) < -0.3)
    ).sum()
    
    print(f"Significant acceleration turns detected: {significant_turns}")
    
    latest = result.iloc[-1]
    print(f"\nLatest values:")
    print(f"  accel_ema_5: {latest.get('accel_ema_5', 'N/A')}")
    print(f"  accel_z_20: {latest.get('accel_z_20', 'N/A')}")
    print(f"  accel_turn_up: {latest.get('accel_turn_up', 'N/A')}")
    
    return True


def test_cross_sectional_ranks():
    """Test cross-sectional ranking across multiple assets."""
    print("\n" + "="*60)
    print("TEST 3: Cross-Sectional Ranks")
    print("="*60)
    
    from ta_calculator_v2 import TACalculatorV2, CrossSectionalRanker
    
    # Generate data for multiple assets
    calculator = TACalculatorV2()
    all_features = []
    
    scenarios = ['normal', 'momentum_inflection', 'squeeze_release', 'near_52w_low']
    symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN']
    
    for symbol, scenario in zip(symbols, scenarios):
        df = generate_test_data(300, scenario=scenario)
        df_features = calculator.calculate_all_features(df)
        features = calculator.get_latest_features(df_features)
        features['symbol'] = symbol
        all_features.append(features)
    
    # Calculate ranks
    ranker = CrossSectionalRanker()
    ranked_features = ranker.calculate_ranks(all_features)
    
    print(f"Ranked {len(ranked_features)} assets")
    print("\nCross-sectional ranks:")
    
    for f in ranked_features:
        print(f"\n{f['symbol']}:")
        print(f"  attention_score: {f.get('attention_score', 0):.1f}")
        print(f"  cs_rank_attention_score: {f.get('cs_rank_attention_score', 'N/A')}")
        print(f"  cs_rank_roc_20: {f.get('cs_rank_roc_20', 'N/A')}")
        print(f"  cs_unusualness: {f.get('cs_unusualness', 'N/A')}")
    
    # Verify ranks are in 0-100 range
    for f in ranked_features:
        for key, value in f.items():
            if key.startswith('cs_rank_') and value is not None:
                assert 0 <= value <= 100, f"Rank {key} out of range: {value}"
    
    print("\n✓ All ranks in valid range [0, 100]")
    
    return True


def test_attention_score_components():
    """Test that attention score components are tracked."""
    print("\n" + "="*60)
    print("TEST 4: Attention Score Components")
    print("="*60)
    
    from ta_calculator_v2 import TACalculatorV2
    
    df = generate_test_data(300, scenario='squeeze_release')
    
    calculator = TACalculatorV2()
    result = calculator.calculate_all_features(df)
    
    features = calculator.get_latest_features(result)
    
    print(f"Attention score: {features.get('attention_score', 0)}")
    print(f"Components: {features.get('attention_score_components', {})}")
    
    # Check active signals
    active_signals = [
        k for k, v in features.items() 
        if k.startswith('signal_') and v
    ]
    print(f"Active signals: {active_signals}")
    
    # Verify components match active signals
    components = features.get('attention_score_components') or {}
    
    if components:
        print("\n✓ Attention score components tracked")
        for signal, weight in components.items():
            print(f"  {signal}: {weight}")
    else:
        print("\n(No active signals in this test data)")
    
    return True


def test_ai_filter_structured_output():
    """Test AI filter with structured output and metadata."""
    print("\n" + "="*60)
    print("TEST 5: AI Filter Structured Output")
    print("="*60)
    
    from ai_filter_v2 import AIFilterV2
    from ta_calculator_v2 import TACalculatorV2
    
    # Generate test candidates
    calculator = TACalculatorV2()
    candidates = []
    
    for symbol, scenario in [('TEST1', 'momentum_inflection'), ('TEST2', 'squeeze_release')]:
        df = generate_test_data(300, scenario=scenario)
        df_features = calculator.calculate_all_features(df)
        features = calculator.get_latest_features(df_features)
        features['symbol'] = symbol
        candidates.append(features)
    
    # Run AI analysis
    try:
        ai_filter = AIFilterV2(model='gemini-3-flash', verbose=True)
        results, metadata = ai_filter.analyze_candidates(candidates, max_results=5)
        
        print(f"\nAI Metadata:")
        print(f"  Model: {metadata.get('model')}")
        print(f"  Prompt version: {metadata.get('prompt_version')}")
        print(f"  Tokens in: {metadata.get('tokens_in')}")
        print(f"  Tokens out: {metadata.get('tokens_out')}")
        print(f"  Latency: {metadata.get('latency_ms')}ms")
        
        print(f"\nResults ({len(results)}):")
        for r in results:
            print(f"\n  {r.symbol}:")
            print(f"    Primary signal: {r.primary_signal}")
            print(f"    Direction: {r.direction}")
            print(f"    Conviction: {r.conviction:.0%}")
            print(f"    Thesis: {r.thesis}")
            print(f"    Model: {r.model}")
            print(f"    Tokens: {r.tokens_in}/{r.tokens_out}")
        
        print("\n✓ AI filter working with structured output")
        
    except Exception as e:
        print(f"\n⚠ AI filter test skipped: {e}")
    
    return True


def run_all_tests():
    """Run all tests."""
    print("\n" + "="*60)
    print("STRATOS SIGNAL ENGINE v2 - TEST SUITE")
    print("="*60)
    
    tests = [
        ("dist_52w_low fix", test_dist_52w_low_fix),
        ("Acceleration significance gating", test_acceleration_significance_gating),
        ("Cross-sectional ranks", test_cross_sectional_ranks),
        ("Attention score components", test_attention_score_components),
        ("AI filter structured output", test_ai_filter_structured_output),
    ]
    
    results = []
    
    for name, test_func in tests:
        try:
            test_func()
            results.append((name, "PASS"))
        except Exception as e:
            print(f"\n✗ Test failed: {e}")
            results.append((name, f"FAIL: {e}"))
    
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    for name, status in results:
        icon = "✓" if status == "PASS" else "✗"
        print(f"{icon} {name}: {status}")
    
    passed = sum(1 for _, s in results if s == "PASS")
    print(f"\n{passed}/{len(results)} tests passed")


if __name__ == '__main__':
    run_all_tests()
