"""
End-to-End Test for Stratos Signal Engine

Tests the full pipeline with real Supabase data and AI analysis.
"""

import sys
import os
sys.path.insert(0, '/home/ubuntu/stratos_signal_engine/src')

from dotenv import load_dotenv
load_dotenv('/home/ubuntu/stratos_signal_engine/config/.env')

from db_service import DatabaseService
from ta_calculator_v2 import TACalculatorV2
from ai_filter import AIFilter
import pandas as pd


def run_e2e_test(num_symbols=20, top_n_for_ai=10):
    """
    Run end-to-end test with real data.
    
    Args:
        num_symbols: Number of symbols to process
        top_n_for_ai: Number of top candidates for AI analysis
    """
    print("=" * 60)
    print("STRATOS SIGNAL ENGINE - END-TO-END TEST")
    print("=" * 60)
    
    # 1. Connect to database
    print("\n[1/5] Connecting to database...")
    db = DatabaseService()
    symbols = db.get_all_symbols()[:num_symbols]
    print(f"✓ Will process {len(symbols)} symbols")
    
    # 2. Calculate technicals for all symbols
    print(f"\n[2/5] Calculating technicals...")
    calculator = TACalculatorV2()
    all_features = []
    
    for i, symbol in enumerate(symbols):
        try:
            prices = db.get_price_history(symbol, limit=300)
            if prices.empty or len(prices) < 50:
                continue
            
            df = calculator.calculate_all_features(prices)
            features = calculator.get_latest_features(df)
            features['symbol'] = symbol
            all_features.append(features)
            
            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{len(symbols)}")
                
        except Exception as e:
            print(f"  ✗ {symbol}: {e}")
    
    print(f"✓ Calculated features for {len(all_features)} symbols")
    
    # 3. Sort by attention score
    print(f"\n[3/5] Ranking by attention score...")
    all_features.sort(key=lambda x: x.get('attention_score', 0), reverse=True)
    
    print("\nTop 10 by Attention Score:")
    print("-" * 60)
    for f in all_features[:10]:
        symbol = f.get('symbol')
        score = f.get('attention_score', 0)
        regime = f.get('trend_regime', 'unknown')
        roc = f.get('roc_20', 0) or 0
        droc = f.get('droc_20', 0) or 0
        squeeze = f.get('squeeze_flag', False)
        
        print(f"  {symbol:6} | Score: {score:5.1f} | {regime:15} | ROC: {roc:+.2%} | dROC: {droc:+.4f} | Squeeze: {squeeze}")
    
    # 4. Get candidates with signals
    print(f"\n[4/5] Filtering candidates with active signals...")
    candidates_with_signals = []
    
    for f in all_features:
        has_signal = any([
            f.get('signal_squeeze_release'),
            f.get('signal_breakout_participation'),
            f.get('signal_momentum_inflection'),
            f.get('signal_trend_ignition'),
            f.get('signal_rs_breakout'),
            f.get('signal_exhaustion'),
            f.get('signal_trend_breakdown'),
        ])
        if has_signal or f.get('attention_score', 0) > 0:
            candidates_with_signals.append(f)
    
    print(f"✓ Found {len(candidates_with_signals)} candidates with signals or attention")
    
    if candidates_with_signals:
        print("\nCandidates with Active Signals:")
        print("-" * 60)
        for f in candidates_with_signals[:15]:
            symbol = f.get('symbol')
            score = f.get('attention_score', 0)
            signals = []
            if f.get('signal_momentum_inflection'): signals.append('momentum_inflection')
            if f.get('signal_squeeze_release'): signals.append('squeeze_release')
            if f.get('signal_breakout_participation'): signals.append('breakout')
            if f.get('signal_trend_ignition'): signals.append('trend_ignition')
            if f.get('signal_exhaustion'): signals.append('exhaustion')
            if f.get('signal_trend_breakdown'): signals.append('breakdown')
            
            signals_str = ', '.join(signals) if signals else 'attention only'
            print(f"  {symbol:6} | Score: {score:5.1f} | Signals: {signals_str}")
    
    # 5. AI Analysis on top candidates
    print(f"\n[5/5] Running AI analysis on top {top_n_for_ai} candidates...")
    
    top_candidates = candidates_with_signals[:top_n_for_ai] if candidates_with_signals else all_features[:top_n_for_ai]
    
    if not top_candidates:
        print("✗ No candidates for AI analysis")
        return
    
    try:
        ai_filter = AIFilter(
            model='gemini-3-flash',
            compact_prompt=True,
            verbose=False
        )
        
        results = ai_filter.analyze_candidates(
            top_candidates,
            universe_context=f"Equity screening - {len(all_features)} symbols analyzed",
            max_results=top_n_for_ai
        )
        
        print(f"✓ AI analysis complete: {len(results)} results")
        
        print("\n" + "=" * 60)
        print("AI ANALYSIS RESULTS")
        print("=" * 60)
        
        for r in results:
            print(f"\n{r.symbol}")
            print(f"  Direction: {r.direction.upper()}")
            print(f"  Conviction: {r.conviction:.0%}")
            print(f"  Signal: {r.primary_signal}")
            print(f"  Thesis: {r.thesis}")
            
    except Exception as e:
        print(f"✗ AI analysis failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("END-TO-END TEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    run_e2e_test(num_symbols=50, top_n_for_ai=10)
