"""
Stratos Signal Engine - Main Orchestrator

This is the main entry point for the signal engine. It orchestrates:
1. Data retrieval from Supabase
2. Technical analysis calculation
3. AI-powered filtering and analysis
4. Signal storage and reporting
"""

import os
import sys
from typing import Dict, List, Optional, Tuple
from datetime import datetime, date, timedelta
import pandas as pd
from dataclasses import asdict
import json
import logging

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ta_calculator_v2 import TACalculatorV2, calculate_features_for_symbol
from ai_filter import AIFilter, create_ai_filter, AssetAnalysis
from db_service import (
    DatabaseService, 
    DailyTechnicals, 
    DailySignal, 
    features_to_technicals
)
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('SignalEngine')


class SignalEngine:
    """
    Main orchestrator for the Stratos Signal Engine.
    
    Coordinates data retrieval, technical analysis, AI filtering,
    and signal storage for medium to long-term trading setups.
    """
    
    def __init__(
        self,
        ai_model: str = 'gemini-3-pro',
        benchmark_symbol: str = 'SPY',
        use_ai: bool = True,
        verbose: bool = True
    ):
        """
        Initialize the signal engine.
        
        Args:
            ai_model: AI model to use for filtering
            benchmark_symbol: Benchmark for relative strength
            use_ai: Whether to use AI filtering
            verbose: Print progress information
        """
        self.benchmark_symbol = benchmark_symbol
        self.use_ai = use_ai
        self.verbose = verbose
        
        # Initialize components
        logger.info("Initializing Signal Engine components...")
        
        try:
            self.db = DatabaseService()
            logger.info("✓ Database service connected")
        except Exception as e:
            logger.warning(f"Database service unavailable: {e}")
            self.db = None
        
        if use_ai:
            try:
                self.ai_filter = create_ai_filter(
                    model=ai_model,
                    fallback_model='gpt-4.1-mini',
                    verbose=verbose
                )
                logger.info(f"✓ AI filter initialized with {ai_model}")
            except Exception as e:
                logger.warning(f"AI filter unavailable: {e}")
                self.ai_filter = None
        else:
            self.ai_filter = None
        
        # Benchmark data cache
        self._benchmark_df = None
    
    def _get_benchmark_data(self, start_date: Optional[str] = None) -> Optional[pd.DataFrame]:
        """Get benchmark price data, with caching."""
        if self._benchmark_df is not None:
            return self._benchmark_df
        
        if self.db is None:
            return None
        
        try:
            self._benchmark_df = self.db.get_benchmark_prices(
                self.benchmark_symbol,
                start_date=start_date,
                limit=500
            )
            return self._benchmark_df
        except Exception as e:
            logger.warning(f"Could not load benchmark data: {e}")
            return None
    
    def calculate_technicals_for_symbol(
        self,
        symbol: str,
        start_date: Optional[str] = None
    ) -> Optional[Dict]:
        """
        Calculate technical features for a single symbol.
        
        Args:
            symbol: Asset symbol
            start_date: Start date for price history
            
        Returns:
            Dictionary of calculated features, or None if failed
        """
        if self.db is None:
            logger.error("Database not available")
            return None
        
        try:
            # Get price data
            prices_df = self.db.get_price_history(symbol, start_date=start_date)
            
            if prices_df.empty:
                logger.warning(f"No price data for {symbol}")
                return None
            
            # Get benchmark data
            benchmark_df = self._get_benchmark_data(start_date)
            
            # Calculate features
            calculator = TACalculatorV2(benchmark_df=benchmark_df)
            df_with_features = calculator.calculate_all_features(prices_df)
            features = calculator.get_latest_features(df_with_features)
            features['symbol'] = symbol
            
            return features
            
        except Exception as e:
            logger.error(f"Error calculating technicals for {symbol}: {e}")
            return None
    
    def run_daily_screening(
        self,
        symbols: Optional[List[str]] = None,
        date_str: Optional[str] = None,
        top_n: int = 50,
        min_attention_score: float = 10,
        save_to_db: bool = True
    ) -> Tuple[List[Dict], List[AssetAnalysis]]:
        """
        Run the daily screening pipeline.
        
        Args:
            symbols: List of symbols to screen (None = all)
            date_str: Date to screen for (None = today)
            top_n: Number of top candidates to analyze with AI
            min_attention_score: Minimum attention score for AI analysis
            save_to_db: Whether to save results to database
            
        Returns:
            Tuple of (all_features, ai_analyses)
        """
        if date_str is None:
            date_str = date.today().isoformat()
        
        logger.info(f"Starting daily screening for {date_str}")
        
        # Get symbols to screen
        if symbols is None and self.db is not None:
            symbols = self.db.get_all_symbols()
        
        if not symbols:
            logger.error("No symbols to screen")
            return [], []
        
        logger.info(f"Screening {len(symbols)} symbols...")
        
        # Calculate technicals for all symbols
        all_features = []
        for i, symbol in enumerate(symbols):
            if self.verbose and (i + 1) % 100 == 0:
                logger.info(f"Progress: {i + 1}/{len(symbols)}")
            
            features = self.calculate_technicals_for_symbol(symbol)
            if features:
                all_features.append(features)
        
        logger.info(f"Calculated features for {len(all_features)} symbols")
        
        # Sort by attention score
        all_features.sort(
            key=lambda x: x.get('attention_score', 0),
            reverse=True
        )
        
        # Save to database
        if save_to_db and self.db is not None:
            self._save_technicals_to_db(all_features, date_str)
        
        # Get top candidates for AI analysis
        top_candidates = [
            f for f in all_features
            if f.get('attention_score', 0) >= min_attention_score
        ][:top_n]
        
        logger.info(f"Found {len(top_candidates)} candidates with attention score >= {min_attention_score}")
        
        # AI analysis
        ai_analyses = []
        if self.ai_filter and top_candidates:
            logger.info(f"Running AI analysis on top {len(top_candidates)} candidates...")
            try:
                ai_analyses = self.ai_filter.analyze_candidates(
                    top_candidates,
                    universe_context=f"Daily screening for {date_str}",
                    max_results=top_n
                )
                logger.info(f"AI analysis complete: {len(ai_analyses)} results")
                
                # Save signals to database
                if save_to_db and self.db is not None:
                    self._save_signals_to_db(ai_analyses, date_str)
                    
            except Exception as e:
                logger.error(f"AI analysis failed: {e}")
        
        return all_features, ai_analyses
    
    def analyze_single_asset(
        self,
        symbol: str,
        detailed: bool = True
    ) -> Optional[AssetAnalysis]:
        """
        Perform detailed analysis on a single asset.
        
        Args:
            symbol: Asset symbol
            detailed: Include full analysis text
            
        Returns:
            AssetAnalysis object or None
        """
        features = self.calculate_technicals_for_symbol(symbol)
        
        if not features:
            return None
        
        if self.ai_filter:
            try:
                return self.ai_filter.analyze_single_asset(
                    symbol,
                    features,
                    detailed=detailed
                )
            except Exception as e:
                logger.error(f"AI analysis failed for {symbol}: {e}")
        
        # Return basic analysis without AI
        return AssetAnalysis(
            symbol=symbol,
            attention_score=features.get('attention_score', 0),
            primary_signal=self._get_primary_signal(features),
            direction=self._get_direction(features),
            conviction=0.5,
            thesis="AI analysis unavailable",
            key_features=features
        )
    
    def _get_primary_signal(self, features: Dict) -> str:
        """Determine primary signal from features."""
        signal_priority = [
            ('signal_momentum_inflection', 'momentum_inflection'),
            ('signal_breakout_participation', 'breakout_participation'),
            ('signal_trend_ignition', 'trend_ignition'),
            ('signal_squeeze_release', 'squeeze_release'),
            ('signal_rs_breakout', 'rs_breakout'),
            ('signal_exhaustion', 'exhaustion'),
            ('signal_trend_breakdown', 'trend_breakdown'),
        ]
        
        for feature_name, signal_name in signal_priority:
            if features.get(feature_name):
                return signal_name
        
        return 'none'
    
    def _get_direction(self, features: Dict) -> str:
        """Determine direction from features."""
        bullish_signals = [
            'signal_momentum_inflection',
            'signal_breakout_participation',
            'signal_trend_ignition',
            'signal_squeeze_release',
            'signal_rs_breakout',
        ]
        
        bearish_signals = [
            'signal_exhaustion',
            'signal_trend_breakdown',
        ]
        
        bullish_count = sum(1 for s in bullish_signals if features.get(s))
        bearish_count = sum(1 for s in bearish_signals if features.get(s))
        
        if bullish_count > bearish_count:
            return 'bullish'
        elif bearish_count > bullish_count:
            return 'bearish'
        else:
            return 'neutral'
    
    def _save_technicals_to_db(self, features_list: List[Dict], date_str: str):
        """Save technical features to database."""
        technicals_list = []
        for features in features_list:
            symbol = features.get('symbol')
            if symbol:
                technicals = features_to_technicals(symbol, date_str, features)
                technicals_list.append(technicals)
        
        if technicals_list:
            count = self.db.upsert_technicals_batch(technicals_list)
            logger.info(f"Saved {count} technical records to database")
    
    def _save_signals_to_db(self, analyses: List[AssetAnalysis], date_str: str):
        """Save AI analyses as signals to database."""
        signals = []
        for analysis in analyses:
            signal = DailySignal(
                symbol=analysis.symbol,
                date=date_str,
                signal_type=analysis.primary_signal,
                direction=analysis.direction,
                strength=analysis.conviction,
                features=analysis.key_features,
                ai_analysis=analysis.thesis
            )
            signals.append(signal)
        
        if signals:
            count = self.db.insert_signals_batch(signals)
            logger.info(f"Saved {count} signals to database")
    
    def get_daily_report(
        self,
        date_str: Optional[str] = None,
        top_n: int = 20
    ) -> Dict:
        """
        Generate a daily report of top signals.
        
        Args:
            date_str: Date for report (None = today)
            top_n: Number of top signals to include
            
        Returns:
            Dictionary with report data
        """
        if date_str is None:
            date_str = date.today().isoformat()
        
        report = {
            'date': date_str,
            'generated_at': datetime.now().isoformat(),
            'top_bullish': [],
            'top_bearish': [],
            'summary': {}
        }
        
        if self.db is None:
            return report
        
        # Get top attention scores
        top_technicals = self.db.get_top_attention_scores(date_str, limit=top_n * 2)
        
        # Get signals
        bullish_signals = self.db.get_signals(
            date_str=date_str,
            direction='bullish',
            limit=top_n
        )
        
        bearish_signals = self.db.get_signals(
            date_str=date_str,
            direction='bearish',
            limit=top_n
        )
        
        report['top_bullish'] = bullish_signals
        report['top_bearish'] = bearish_signals
        
        # Summary stats
        report['summary'] = {
            'total_screened': len(top_technicals),
            'bullish_signals': len(bullish_signals),
            'bearish_signals': len(bearish_signals),
            'avg_attention_score': sum(t.get('attention_score', 0) for t in top_technicals) / len(top_technicals) if top_technicals else 0
        }
        
        return report


def main():
    """Main entry point for running the signal engine."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Stratos Signal Engine')
    parser.add_argument('--symbols', nargs='+', help='Symbols to analyze')
    parser.add_argument('--date', help='Date to analyze (YYYY-MM-DD)')
    parser.add_argument('--top-n', type=int, default=50, help='Top N for AI analysis')
    parser.add_argument('--no-ai', action='store_true', help='Skip AI analysis')
    parser.add_argument('--no-save', action='store_true', help='Skip database save')
    parser.add_argument('--single', help='Analyze single symbol')
    parser.add_argument('--report', action='store_true', help='Generate daily report')
    
    args = parser.parse_args()
    
    # Initialize engine
    engine = SignalEngine(
        use_ai=not args.no_ai,
        verbose=True
    )
    
    if args.single:
        # Single asset analysis
        analysis = engine.analyze_single_asset(args.single, detailed=True)
        if analysis:
            print(f"\n{'='*60}")
            print(f"Analysis for {analysis.symbol}")
            print(f"{'='*60}")
            print(f"Attention Score: {analysis.attention_score}")
            print(f"Primary Signal: {analysis.primary_signal}")
            print(f"Direction: {analysis.direction}")
            print(f"Conviction: {analysis.conviction:.0%}")
            print(f"Thesis: {analysis.thesis}")
            if analysis.analysis:
                print(f"\nDetailed Analysis:\n{analysis.analysis}")
    
    elif args.report:
        # Generate report
        report = engine.get_daily_report(args.date)
        print(json.dumps(report, indent=2, default=str))
    
    else:
        # Run daily screening
        all_features, ai_analyses = engine.run_daily_screening(
            symbols=args.symbols,
            date_str=args.date,
            top_n=args.top_n,
            save_to_db=not args.no_save
        )
        
        # Print summary
        print(f"\n{'='*60}")
        print(f"Screening Complete")
        print(f"{'='*60}")
        print(f"Total symbols analyzed: {len(all_features)}")
        print(f"AI analyses generated: {len(ai_analyses)}")
        
        if ai_analyses:
            print(f"\nTop Signals:")
            for i, analysis in enumerate(ai_analyses[:10], 1):
                print(f"  {i}. {analysis.symbol}: {analysis.direction} ({analysis.conviction:.0%})")
                print(f"     {analysis.thesis}")


if __name__ == "__main__":
    main()
