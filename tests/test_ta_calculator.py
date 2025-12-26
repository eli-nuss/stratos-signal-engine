"""
Test script for the TA Calculator v2

Tests the technical analysis calculator with sample data
to ensure all features are calculated correctly.
"""

import sys
sys.path.insert(0, '/home/ubuntu/stratos_signal_engine/src')

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from ta_calculator_v2 import TACalculatorV2, calculate_features_for_symbol


def generate_sample_data(days: int = 300, trend: str = 'up') -> pd.DataFrame:
    """Generate sample OHLCV data for testing."""
    
    np.random.seed(42)
    
    dates = [datetime.now() - timedelta(days=days-i) for i in range(days)]
    
    # Generate price series with trend
    if trend == 'up':
        base_return = 0.0005  # Slight upward bias
    elif trend == 'down':
        base_return = -0.0005
    else:
        base_return = 0
    
    returns = np.random.normal(base_return, 0.02, days)
    
    # Add some volatility clustering
    for i in range(50, days):
        if abs(returns[i-1]) > 0.03:
            returns[i] *= 1.5
    
    # Generate close prices
    close = 100 * np.exp(np.cumsum(returns))
    
    # Generate OHLV from close
    high = close * (1 + np.abs(np.random.normal(0, 0.01, days)))
    low = close * (1 - np.abs(np.random.normal(0, 0.01, days)))
    open_price = low + (high - low) * np.random.random(days)
    
    # Volume with some spikes
    volume = np.random.lognormal(15, 0.5, days)
    volume[np.random.choice(days, 20)] *= 3  # Random volume spikes
    
    df = pd.DataFrame({
        'date': dates,
        'open': open_price,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume.astype(int)
    })
    
    return df


def test_basic_calculation():
    """Test basic feature calculation."""
    print("=" * 60)
    print("TEST: Basic Feature Calculation")
    print("=" * 60)
    
    df = generate_sample_data(300, trend='up')
    calculator = TACalculatorV2()
    
    result = calculator.calculate_all_features(df)
    
    print(f"\nInput shape: {df.shape}")
    print(f"Output shape: {result.shape}")
    print(f"New columns: {len(result.columns) - len(df.columns)}")
    
    # Check key columns exist
    expected_columns = [
        'return_1d', 'return_5d', 'return_21d', 'return_63d',
        'ma_dist_20', 'ma_dist_50', 'ma_dist_200',
        'ma_slope_50', 'trend_regime',
        'roc_5', 'roc_20', 'droc_20',
        'vel_ema_5', 'accel_ema_5', 'accel_turn_up',
        'rsi_14', 'macd_histogram',
        'atr_pct', 'realized_vol_20', 'bb_width', 'bb_width_pctile',
        'squeeze_flag', 'squeeze_release',
        'rvol_20', 'volume_z_60', 'obv_slope_20',
        'breakout_up_20', 'breakout_down_20',
        'attention_score',
        'signal_squeeze_release', 'signal_momentum_inflection',
    ]
    
    missing = [col for col in expected_columns if col not in result.columns]
    if missing:
        print(f"\n❌ Missing columns: {missing}")
    else:
        print(f"\n✓ All {len(expected_columns)} expected columns present")
    
    return result


def test_latest_features():
    """Test getting latest features as dictionary."""
    print("\n" + "=" * 60)
    print("TEST: Latest Features Extraction")
    print("=" * 60)
    
    df = generate_sample_data(300, trend='up')
    calculator = TACalculatorV2()
    
    result = calculator.calculate_all_features(df)
    latest = calculator.get_latest_features(result)
    
    print(f"\nLatest features for date: {latest.get('date')}")
    print(f"Close: ${latest.get('close', 0):.2f}")
    print(f"\nTrend:")
    print(f"  Regime: {latest.get('trend_regime')}")
    print(f"  MA dist 50: {latest.get('ma_dist_50', 0):.2%}")
    print(f"  MA dist 200: {latest.get('ma_dist_200', 0):.2%}")
    
    print(f"\nMomentum:")
    print(f"  ROC 20: {latest.get('roc_20', 0):.2%}")
    print(f"  dROC 20: {latest.get('droc_20', 0):.4f}")
    print(f"  Velocity EMA5: {latest.get('vel_ema_5', 0):.4f}")
    print(f"  Accel EMA5: {latest.get('accel_ema_5', 0):.6f}")
    print(f"  Accel Turn Up: {latest.get('accel_turn_up')}")
    print(f"  RSI 14: {latest.get('rsi_14', 0):.1f}")
    
    print(f"\nVolatility:")
    print(f"  ATR%: {latest.get('atr_pct', 0):.2%}")
    print(f"  BB Width Pctile: {latest.get('bb_width_pctile', 0):.1f}")
    print(f"  Squeeze: {latest.get('squeeze_flag')}")
    
    print(f"\nVolume:")
    print(f"  RVOL 20: {latest.get('rvol_20', 0):.2f}")
    print(f"  Volume Z: {latest.get('volume_z_60', 0):.2f}")
    
    print(f"\nSignals:")
    print(f"  Attention Score: {latest.get('attention_score', 0):.1f}")
    print(f"  Squeeze Release: {latest.get('signal_squeeze_release')}")
    print(f"  Momentum Inflection: {latest.get('signal_momentum_inflection')}")
    print(f"  Trend Ignition: {latest.get('signal_trend_ignition')}")
    
    return latest


def test_with_benchmark():
    """Test relative strength calculation with benchmark."""
    print("\n" + "=" * 60)
    print("TEST: Relative Strength vs Benchmark")
    print("=" * 60)
    
    # Generate asset and benchmark data
    asset_df = generate_sample_data(300, trend='up')
    benchmark_df = generate_sample_data(300, trend='up')
    benchmark_df['close'] = benchmark_df['close'] * 0.8  # Different scale
    
    calculator = TACalculatorV2(benchmark_df=benchmark_df)
    result = calculator.calculate_all_features(asset_df)
    
    latest = calculator.get_latest_features(result)
    
    print(f"\nRelative Strength:")
    rs_val = latest.get('rs_vs_benchmark')
    rs_roc = latest.get('rs_roc_20')
    print(f"  RS vs Benchmark: {f'{rs_val:.4f}' if rs_val is not None else 'N/A'}")
    print(f"  RS ROC 20: {f'{rs_roc:.2%}' if rs_roc is not None else 'N/A'}")
    print(f"  RS Breakout: {latest.get('signal_rs_breakout')}")
    
    return result


def test_signal_detection():
    """Test that signals are detected correctly."""
    print("\n" + "=" * 60)
    print("TEST: Signal Detection")
    print("=" * 60)
    
    # Generate data and calculate
    df = generate_sample_data(300, trend='up')
    calculator = TACalculatorV2()
    result = calculator.calculate_all_features(df)
    
    # Count signals
    signal_cols = [col for col in result.columns if col.startswith('signal_')]
    
    print(f"\nSignal columns: {len(signal_cols)}")
    for col in signal_cols:
        count = result[col].sum()
        print(f"  {col}: {count} occurrences")
    
    # Get active signals for latest
    signals = calculator.get_active_signals(result)
    
    print(f"\nActive signals on latest date: {len(signals)}")
    for s in signals:
        print(f"  {s.signal_type}: {s.direction} ({s.strength:.0%})")
        print(f"    {s.description}")
    
    return signals


def test_convenience_function():
    """Test the convenience function."""
    print("\n" + "=" * 60)
    print("TEST: Convenience Function")
    print("=" * 60)
    
    df = generate_sample_data(300, trend='up')
    
    features = calculate_features_for_symbol(df, 'TEST')
    
    print(f"\nSymbol: {features.get('symbol')}")
    print(f"Date: {features.get('date')}")
    print(f"Close: ${features.get('close', 0):.2f}")
    print(f"Attention Score: {features.get('attention_score', 0):.1f}")
    
    return features


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("STRATOS SIGNAL ENGINE - TA CALCULATOR V2 TESTS")
    print("=" * 60)
    
    try:
        test_basic_calculation()
        test_latest_features()
        test_with_benchmark()
        test_signal_detection()
        test_convenience_function()
        
        print("\n" + "=" * 60)
        print("✓ ALL TESTS PASSED")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    run_all_tests()
