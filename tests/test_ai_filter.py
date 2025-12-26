"""
Test AI Filter with Gemini 3 Pro

Tests the AI filtering layer with real data.
"""

import sys
import os
sys.path.insert(0, '/home/ubuntu/stratos_signal_engine/src')

from dotenv import load_dotenv
load_dotenv('/home/ubuntu/stratos_signal_engine/config/.env')

import json


def test_gemini_connection():
    """Test basic Gemini API connection."""
    print("=" * 60)
    print("TEST: Gemini API Connection")
    print("=" * 60)
    
    from openai import OpenAI
    
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        print("✗ GEMINI_API_KEY not found")
        return False
    
    print(f"✓ API key found: {api_key[:10]}...")
    
    # Test with Gemini 2.5 Flash first (more stable)
    client = OpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    
    try:
        # Try Gemini 2.5 Flash
        print("\nTesting gemini-2.5-flash...")
        response = client.chat.completions.create(
            model="gemini-2.5-flash",
            messages=[
                {"role": "user", "content": "Say 'Hello from Gemini!' in exactly those words."}
            ],
            max_tokens=50
        )
        print(f"✓ gemini-2.5-flash: {response.choices[0].message.content}")
        return True
        
    except Exception as e:
        print(f"✗ Gemini connection failed: {e}")
        return False


def test_ai_filter_with_sample_data():
    """Test AI filter with sample technical data."""
    print("\n" + "=" * 60)
    print("TEST: AI Filter with Sample Data")
    print("=" * 60)
    
    from ai_filter import AIFilter, create_ai_filter
    
    # Sample candidates with various signals
    sample_candidates = [
        {
            'symbol': 'AAPL',
            'attention_score': 45,
            'trend_regime': 'uptrend',
            'roc_20': 0.05,
            'droc_20': 0.02,
            'vel_ema_5': 0.008,
            'accel_ema_5': 0.002,
            'bb_width_pctile': 15,
            'squeeze_flag': False,
            'squeeze_release': True,
            'rvol_20': 1.8,
            'obv_slope_20': 0.05,
            'dist_52w_high': -0.05,
            'rsi_14': 58,
            'signal_squeeze_release': True,
            'signal_trend_ignition': True,
            'signal_momentum_inflection': False,
        },
        {
            'symbol': 'NVDA',
            'attention_score': 60,
            'trend_regime': 'strong_uptrend',
            'roc_20': 0.15,
            'droc_20': -0.02,
            'vel_ema_5': 0.012,
            'accel_ema_5': -0.001,
            'bb_width_pctile': 75,
            'squeeze_flag': False,
            'rvol_20': 1.2,
            'obv_slope_20': 0.02,
            'dist_52w_high': -0.02,
            'rsi_14': 72,
            'signal_exhaustion': True,
            'signal_squeeze_release': False,
        },
        {
            'symbol': 'TSLA',
            'attention_score': 55,
            'trend_regime': 'downtrend',
            'roc_20': -0.08,
            'droc_20': 0.03,
            'vel_ema_5': -0.005,
            'accel_ema_5': 0.003,
            'bb_width_pctile': 25,
            'squeeze_flag': True,
            'rvol_20': 2.1,
            'obv_slope_20': 0.01,
            'dist_52w_high': -0.35,
            'dist_52w_low': 0.08,
            'rsi_14': 35,
            'signal_momentum_inflection': True,
            'signal_squeeze_release': False,
        },
    ]
    
    try:
        # Try with gemini-3-flash
        print("\nInitializing AI Filter with gemini-3-flash...")
        ai_filter = AIFilter(
            model='gemini-3-flash',
            compact_prompt=True,  # Use compact for faster testing
            verbose=True
        )
        print("✓ AI Filter initialized")
        
        print("\nAnalyzing candidates...")
        results = ai_filter.analyze_candidates(
            sample_candidates,
            universe_context="Test universe - tech stocks",
            max_results=5
        )
        
        print(f"\n✓ Analysis complete: {len(results)} results")
        
        for r in results:
            print(f"\n{r.symbol}:")
            print(f"  Direction: {r.direction}")
            print(f"  Conviction: {r.conviction:.0%}")
            print(f"  Primary Signal: {r.primary_signal}")
            print(f"  Thesis: {r.thesis}")
        
        return results
        
    except Exception as e:
        print(f"✗ AI Filter test failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_single_asset_analysis():
    """Test detailed single asset analysis."""
    print("\n" + "=" * 60)
    print("TEST: Single Asset Analysis")
    print("=" * 60)
    
    from ai_filter import AIFilter
    
    features = {
        'symbol': 'MSFT',
        'date': '2025-12-25',
        'close': 425.50,
        'attention_score': 40,
        'trend_regime': 'uptrend',
        'roc_5': 0.02,
        'roc_20': 0.06,
        'roc_63': 0.12,
        'droc_20': 0.015,
        'vel_ema_5': 0.006,
        'accel_ema_5': 0.0015,
        'accel_turn_up': True,
        'bb_width': 0.08,
        'bb_width_pctile': 22,
        'squeeze_flag': False,
        'squeeze_release': False,
        'rvol_20': 1.3,
        'volume_z_60': 0.8,
        'obv_slope_20': 0.03,
        'dist_52w_high': -0.08,
        'dist_52w_low': 0.25,
        'rsi_14': 55,
        'macd_histogram': 0.5,
        'ma_dist_50': 0.03,
        'ma_dist_200': 0.12,
        'signal_trend_ignition': True,
        'signal_momentum_inflection': False,
    }
    
    try:
        ai_filter = AIFilter(
            model='gemini-3-flash',
            compact_prompt=False,  # Full prompt for detailed analysis
            verbose=True
        )
        
        print("\nAnalyzing MSFT...")
        analysis = ai_filter.analyze_single_asset(
            'MSFT',
            features,
            detailed=True
        )
        
        print(f"\n✓ Analysis complete")
        print(f"\nSymbol: {analysis.symbol}")
        print(f"Attention Score: {analysis.attention_score}")
        print(f"Direction: {analysis.direction}")
        print(f"Conviction: {analysis.conviction:.0%}")
        print(f"Primary Signal: {analysis.primary_signal}")
        print(f"Thesis: {analysis.thesis}")
        
        if analysis.analysis:
            print(f"\nDetailed Analysis:\n{'-'*40}")
            print(analysis.analysis[:1000] + "..." if len(analysis.analysis) > 1000 else analysis.analysis)
        
        return analysis
        
    except Exception as e:
        print(f"✗ Single asset analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def run_all_tests():
    """Run all AI filter tests."""
    print("\n" + "=" * 60)
    print("STRATOS SIGNAL ENGINE - AI FILTER TESTS")
    print("=" * 60)
    
    # Test connection
    if not test_gemini_connection():
        print("\n✗ Cannot proceed without Gemini connection")
        return
    
    # Test with sample data
    test_ai_filter_with_sample_data()
    
    # Test single asset
    test_single_asset_analysis()
    
    print("\n" + "=" * 60)
    print("AI FILTER TESTS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
