"""
Full scan script for Signal Engine v3.
Uses the new deterministic template-based AI filter.
"""

import os
import sys
import json
import pandas as pd
from datetime import datetime, date
from typing import List, Dict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# Set environment variables
os.environ['GEMINI_API_KEY'] = 'AIzaSyBviVxekDy2NGFxFJFyRoAqypokUhhKTsE'

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), '..', 'config', '.env'))

from supabase import create_client
from ta_calculator_v2 import TACalculatorV2, CrossSectionalRanker
from ai_filter_v3 import AIFilterV3

# Top market cap companies
TOP_MARKET_CAP = [
    'AAPL', 'MSFT', 'GOOGL', 'GOOG', 'AMZN', 'NVDA', 'META', 'TSLA', 'BRK-B',
    'LLY', 'V', 'UNH', 'JPM', 'XOM', 'MA', 'JNJ', 'WMT', 'PG', 'HD',
    'AVGO', 'ORCL', 'CVX', 'MRK', 'ABBV', 'COST', 'KO', 'PEP', 'BAC', 'CRM',
    'AMD', 'NFLX', 'TMO', 'MCD', 'CSCO', 'ACN', 'ADBE', 'ABT', 'DHR', 'LIN',
    'WFC', 'CMCSA', 'TXN', 'DIS', 'VZ', 'PM', 'NEE', 'INTC', 'IBM', 'QCOM',
    'PLTR', 'COIN', 'MSTR', 'HOOD', 'SQ', 'SHOP', 'SNOW', 'DDOG', 'NET', 'CRWD',
    'ZS', 'PANW', 'OKTA', 'MDB', 'TTD', 'ROKU', 'U', 'RBLX', 'ABNB', 'DASH',
    'ASML', 'TSM', 'AMAT', 'LRCX', 'KLAC', 'MRVL', 'MU', 'ON', 'ADI', 'MCHP',
    'OXY', 'SLB', 'EOG', 'COP', 'PSX', 'VLO', 'MPC', 'HAL', 'DVN', 'FANG',
    'GS', 'MS', 'BLK', 'SCHW', 'C', 'AXP', 'USB', 'PNC', 'TFC', 'COF',
    'PFE', 'BMY', 'GILD', 'AMGN', 'VRTX', 'REGN', 'ISRG', 'MDT', 'SYK', 'BSX',
    'NKE', 'SBUX', 'TGT', 'LOW', 'TJX', 'BKNG', 'MAR', 'CMG', 'YUM', 'ORLY',
    'CAT', 'DE', 'UNP', 'HON', 'BA', 'RTX', 'LMT', 'GE', 'MMM', 'UPS',
]


def run_full_scan_v3():
    """Run full scan with v3 AI filter."""
    
    print("="*70)
    print("STRATOS SIGNAL ENGINE v3 - FULL SCAN")
    print(f"Date: {date.today().isoformat()}")
    print("Using: Deterministic templates + structured JSON output")
    print("="*70)
    
    # Connect to Supabase
    url = os.getenv('SUPABASE_URL', 'https://wfogbaipiqootjrsprde.supabase.co')
    key = os.getenv('SUPABASE_KEY', 'eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6Indmb2diYWlwaXFvb3RqcnNwcmRlIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NjYxOTQ4NDQsImV4cCI6MjA4MTc3MDg0NH0.DWjb0nVian7a9njxbGR9VjAsWQuWuHI375PgEHH1TRw')
    client = create_client(url, key)
    
    print(f"\n✓ Connected to Supabase")
    
    # Initialize components
    calculator = TACalculatorV2()
    ranker = CrossSectionalRanker()
    
    # Fetch price data
    print(f"\n1. Fetching price data for {len(TOP_MARKET_CAP)} symbols...")
    
    price_data = {}
    symbols_with_data = []
    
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
        except:
            pass
    
    print(f"   ✓ Found data for {len(symbols_with_data)} symbols")
    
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
    
    bullish_candidates = [f for f in all_features if f.get('attention_score', 0) >= 15]
    bearish_candidates = [f for f in all_features if f.get('attention_score', 0) <= -15]
    
    bullish_candidates.sort(key=lambda x: x.get('attention_score', 0), reverse=True)
    bearish_candidates.sort(key=lambda x: x.get('attention_score', 0))
    
    print(f"   Bullish candidates (score >= 15): {len(bullish_candidates)}")
    print(f"   Bearish candidates (score <= -15): {len(bearish_candidates)}")
    
    # AI Analysis with v3
    print(f"\n5. Running AI analysis with v3 (deterministic templates)...")
    
    ai_filter = AIFilterV3(model='gemini-3-flash', verbose=True)
    
    all_results = []
    
    # Analyze bullish
    if bullish_candidates:
        print(f"\n   Analyzing {min(len(bullish_candidates), 15)} bullish candidates...")
        results, metadata = ai_filter.analyze_candidates(
            bullish_candidates[:15],
            universe_context="Top US Equities by Market Cap",
            max_results=10
        )
        all_results.extend(results)
        print(f"   ✓ AI returned {len(results)} bullish signals")
    
    # Analyze bearish
    if bearish_candidates:
        print(f"\n   Analyzing {min(len(bearish_candidates), 10)} bearish candidates...")
        results, metadata = ai_filter.analyze_candidates(
            bearish_candidates[:10],
            universe_context="Top US Equities - Exit Signals",
            max_results=5
        )
        all_results.extend(results)
        print(f"   ✓ AI returned {len(results)} bearish signals")
    
    # Display results
    print("\n" + "="*70)
    print("SCAN RESULTS - v3 STRUCTURED OUTPUT")
    print("="*70)
    
    # Sort by confidence
    all_results.sort(key=lambda x: x.confidence, reverse=True)
    
    for r in all_results:
        direction_emoji = "🟢" if r.direction == "bullish" else "🔴" if r.direction == "bearish" else "⚪"
        
        print(f"\n{direction_emoji} {r.symbol} | {r.attention_level} | {r.confidence:.0%} confidence")
        print(f"   Patterns: {', '.join(r.pattern_labels)}")
        print(f"   Direction: {r.direction} | Regime: {r.regime_context}")
        
        print(f"\n   WHY NOW:")
        for item in r.why_now[:3]:
            print(f"   • {item.get('feature')}: {item.get('value')} - {item.get('context')}")
        
        print(f"\n   ENTRY TRIGGERS:")
        for trigger in r.entry_triggers[:2]:
            print(f"   → {trigger}")
        
        print(f"\n   INVALIDATION:")
        for trigger in r.invalidation_triggers[:2]:
            print(f"   ✗ {trigger}")
        
        print(f"\n   WATCH NEXT 1-3 DAYS:")
        for item in r.next_1_3_day_watchlist[:2]:
            print(f"   👁 {item}")
        
        print("-"*70)
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Symbols scanned: {len(all_features)}")
    print(f"Bullish candidates: {len(bullish_candidates)}")
    print(f"Bearish candidates: {len(bearish_candidates)}")
    print(f"AI signals generated: {len(all_results)}")
    print(f"Prompt version: stratos_v2_20251226")
    print(f"Template version: signal_templates_v2_20251226")
    
    return all_results


if __name__ == '__main__':
    run_full_scan_v3()
