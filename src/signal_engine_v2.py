"""
Stratos Signal Engine v2 - Main Orchestrator

Improved version with:
- Asset registry with canonical IDs
- Signal state machine with debouncing
- Cross-sectional ranking
- Structured AI output
- Versioned storage
"""

import os
from typing import Dict, List, Optional, Tuple
from datetime import date, datetime
from dataclasses import asdict
import pandas as pd
from dotenv import load_dotenv

from ta_calculator_v2 import (
    TACalculatorV2, 
    CrossSectionalRanker,
    calculate_universe_features
)
from ai_filter_v2 import AIFilterV2, AIAnalysisResult, create_signal_from_analysis
from db_service_v2 import (
    DatabaseServiceV2, 
    DailyTechnicalsV2, 
    DailySignalV2,
    SignalState,
    features_to_technicals_v2
)

load_dotenv()


class SignalEngineV2:
    """
    Enhanced Signal Engine with full feature set.
    
    Workflow:
    1. Fetch price data for universe
    2. Calculate technical features with cross-sectional ranks
    3. Run deterministic attention scoring
    4. Filter top candidates through AI
    5. Store results with state machine
    6. Manage signal lifecycle (new -> active -> ended/invalidated)
    """
    
    VERSION = "2.0"
    
    def __init__(
        self,
        ai_model: str = 'gemini-3-flash',
        verbose: bool = False
    ):
        """Initialize the signal engine."""
        self.db = DatabaseServiceV2()
        self.ta_calculator = TACalculatorV2()
        self.ranker = CrossSectionalRanker()
        self.ai_filter = AIFilterV2(model=ai_model, verbose=verbose)
        self.verbose = verbose
    
    def run_daily_scan(
        self,
        asset_type: str = 'equity',
        symbols: Optional[List[str]] = None,
        attention_threshold: float = 15.0,
        max_ai_candidates: int = 50,
        max_signals: int = 20
    ) -> Dict:
        """
        Run the full daily scanning pipeline.
        
        Args:
            asset_type: Type of assets to scan
            symbols: Optional list of symbols (if None, scans all)
            attention_threshold: Minimum attention score for AI analysis
            max_ai_candidates: Max candidates to send to AI
            max_signals: Max signals to generate
            
        Returns:
            Summary dict with results and metadata
        """
        start_time = datetime.now()
        
        if self.verbose:
            print(f"Starting daily scan for {asset_type}...")
        
        # Step 1: Fetch price data
        price_data = self._fetch_price_data(asset_type, symbols)
        
        if self.verbose:
            print(f"Fetched price data for {len(price_data)} symbols")
        
        # Step 2: Calculate features for all assets
        all_features = self._calculate_all_features(price_data)
        
        if self.verbose:
            print(f"Calculated features for {len(all_features)} assets")
        
        # Step 3: Filter by attention score
        candidates = [
            f for f in all_features 
            if abs(f.get('attention_score', 0)) >= attention_threshold
        ]
        
        # Sort by absolute attention score
        candidates.sort(key=lambda x: abs(x.get('attention_score', 0)), reverse=True)
        candidates = candidates[:max_ai_candidates]
        
        if self.verbose:
            print(f"Found {len(candidates)} candidates above threshold")
        
        # Step 4: AI analysis
        ai_results, ai_metadata = [], {}
        if candidates:
            ai_results, ai_metadata = self.ai_filter.analyze_candidates(
                candidates,
                universe_context=f"{asset_type.title()} universe",
                max_results=max_signals
            )
            
            if self.verbose:
                print(f"AI analyzed {len(ai_results)} signals")
        
        # Step 5: Store technicals and signals
        stored_technicals = self._store_technicals(all_features, asset_type)
        stored_signals = self._store_signals(ai_results, candidates, asset_type)
        
        # Step 6: Update signal states
        updated_signals = self._update_signal_states(asset_type)
        
        elapsed = (datetime.now() - start_time).total_seconds()
        
        return {
            'date': date.today().isoformat(),
            'asset_type': asset_type,
            'symbols_scanned': len(price_data),
            'features_calculated': len(all_features),
            'candidates_above_threshold': len(candidates),
            'signals_generated': len(stored_signals),
            'technicals_stored': stored_technicals,
            'signals_updated': updated_signals,
            'ai_metadata': ai_metadata,
            'elapsed_seconds': elapsed,
            'version': self.VERSION,
            'signals': [asdict(r) for r in ai_results],
        }
    
    def _fetch_price_data(
        self,
        asset_type: str,
        symbols: Optional[List[str]]
    ) -> Dict[str, pd.DataFrame]:
        """Fetch price data for all symbols."""
        
        price_data = {}
        
        if asset_type == 'equity':
            # Fetch from equity_daily_prices
            if symbols:
                query_symbols = symbols
            else:
                # Get all symbols with data
                result = self.db.client.table('equity_metadata').select('symbol').execute()
                query_symbols = [r['symbol'] for r in result.data]
            
            for symbol in query_symbols:
                try:
                    result = self.db.client.table('equity_daily_prices').select(
                        'date, open, high, low, close, volume'
                    ).eq('symbol', symbol).order('date', desc=True).limit(300).execute()
                    
                    if result.data and len(result.data) >= 50:
                        df = pd.DataFrame(result.data)
                        df['date'] = pd.to_datetime(df['date'])
                        df = df.sort_values('date').reset_index(drop=True)
                        price_data[symbol] = df
                        
                except Exception as e:
                    if self.verbose:
                        print(f"Error fetching {symbol}: {e}")
        
        elif asset_type == 'crypto':
            # Fetch from observations table
            # This requires joining with tokens and metrics tables
            # Implementation depends on your crypto data structure
            pass
        
        return price_data
    
    def _calculate_all_features(
        self,
        price_data: Dict[str, pd.DataFrame]
    ) -> List[Dict]:
        """Calculate features for all assets with cross-sectional ranks."""
        
        all_features = []
        
        for symbol, df in price_data.items():
            try:
                df_with_features = self.ta_calculator.calculate_all_features(df)
                features = self.ta_calculator.get_latest_features(df_with_features)
                features['symbol'] = symbol
                all_features.append(features)
            except Exception as e:
                if self.verbose:
                    print(f"Error calculating features for {symbol}: {e}")
        
        # Add cross-sectional ranks
        if all_features:
            all_features = self.ranker.calculate_ranks(all_features)
        
        return all_features
    
    def _store_technicals(
        self,
        all_features: List[Dict],
        asset_type: str
    ) -> int:
        """Store technicals to database."""
        
        stored = 0
        
        for features in all_features:
            try:
                symbol = features.get('symbol')
                if not symbol:
                    continue
                
                # Get or create asset_id
                asset_id = self.db.get_or_create_asset(
                    symbol=symbol,
                    asset_type=asset_type
                )
                
                # Convert to DailyTechnicalsV2
                technicals = features_to_technicals_v2(
                    features=features,
                    asset_id=asset_id,
                    feature_version=self.VERSION,
                    calc_version=f"signal_engine_{self.VERSION}"
                )
                
                if self.db.save_technicals(technicals):
                    stored += 1
                    
            except Exception as e:
                if self.verbose:
                    print(f"Error storing technicals for {features.get('symbol')}: {e}")
        
        return stored
    
    def _store_signals(
        self,
        ai_results: List[AIAnalysisResult],
        candidates: List[Dict],
        asset_type: str
    ) -> List[int]:
        """Store signals with AI analysis."""
        
        signal_ids = []
        
        # Create lookup for candidate features
        candidate_map = {c.get('symbol'): c for c in candidates}
        
        for result in ai_results:
            try:
                symbol = result.symbol
                features = candidate_map.get(symbol, {})
                
                # Get asset_id
                asset_id = self.db.get_or_create_asset(
                    symbol=symbol,
                    asset_type=asset_type
                )
                
                # Create signal
                signal = DailySignalV2(
                    asset_id=asset_id,
                    signal_type=result.primary_signal,
                    triggered_at=date.today().isoformat(),
                    direction=result.direction,
                    state=SignalState.NEW.value,
                    strength=result.conviction,
                    attention_score_at_trigger=result.attention_score,
                    features_at_trigger=features,
                    ai_analysis_json=result.analysis_json,
                    ai_model=result.model,
                    ai_prompt_version=result.prompt_version,
                    ai_tokens_in=result.tokens_in,
                    ai_tokens_out=result.tokens_out,
                    ai_latency_ms=result.latency_ms,
                    ai_conviction=result.conviction,
                    ai_thesis=result.thesis,
                    ai_primary_signal=result.primary_signal,
                )
                
                signal_id = self.db.create_signal(signal, check_cooldown=True)
                
                if signal_id:
                    signal_ids.append(signal_id)
                    
            except Exception as e:
                if self.verbose:
                    print(f"Error storing signal for {result.symbol}: {e}")
        
        return signal_ids
    
    def _update_signal_states(self, asset_type: str) -> int:
        """Update states for existing signals."""
        
        updated = 0
        
        # Get signals needing update
        signals = self.db.get_signals_needing_update(date.today().isoformat())
        
        for signal in signals:
            try:
                signal_id = signal['id']
                asset = signal.get('assets', {})
                
                if asset.get('asset_type') != asset_type:
                    continue
                
                # Get current features for this asset
                symbol = asset.get('symbol')
                
                # Fetch latest technicals
                result = self.db.client.table('daily_technicals_v2').select('*').eq(
                    'asset_id', signal['asset_id']
                ).order('date', desc=True).limit(1).execute()
                
                if not result.data:
                    continue
                
                current_features = result.data[0]
                
                # Check for invalidation
                reason = self.db.check_signal_invalidation(signal_id, current_features)
                
                if reason:
                    self.db.update_signal_state(signal_id, SignalState.INVALIDATED, reason)
                    updated += 1
                elif signal['state'] == 'new':
                    # Transition new to active
                    self.db.update_signal_state(signal_id, SignalState.ACTIVE)
                    updated += 1
                    
            except Exception as e:
                if self.verbose:
                    print(f"Error updating signal {signal.get('id')}: {e}")
        
        return updated
    
    def get_daily_digest(self) -> List[Dict]:
        """Get today's new signals for digest."""
        return self.db.get_daily_digest()
    
    def get_active_signals(
        self,
        asset_type: Optional[str] = None
    ) -> List[Dict]:
        """Get all active signals."""
        return self.db.get_active_signals(asset_type=asset_type)
    
    def get_top_attention(
        self,
        asset_type: Optional[str] = None,
        limit: int = 50
    ) -> List[Dict]:
        """Get top assets by attention score."""
        return self.db.get_top_attention(
            date_str=date.today().isoformat(),
            asset_type=asset_type,
            limit=limit
        )


def run_daily_pipeline(
    asset_type: str = 'equity',
    verbose: bool = True
) -> Dict:
    """
    Convenience function to run the daily pipeline.
    
    Usage:
        from signal_engine_v2 import run_daily_pipeline
        results = run_daily_pipeline('equity')
    """
    engine = SignalEngineV2(verbose=verbose)
    return engine.run_daily_scan(asset_type=asset_type)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Run Stratos Signal Engine v2')
    parser.add_argument('--asset-type', default='equity', choices=['equity', 'crypto'])
    parser.add_argument('--verbose', action='store_true')
    
    args = parser.parse_args()
    
    results = run_daily_pipeline(
        asset_type=args.asset_type,
        verbose=args.verbose
    )
    
    print("\n" + "="*60)
    print("DAILY SCAN COMPLETE")
    print("="*60)
    print(f"Date: {results['date']}")
    print(f"Symbols scanned: {results['symbols_scanned']}")
    print(f"Signals generated: {results['signals_generated']}")
    print(f"Elapsed: {results['elapsed_seconds']:.1f}s")
    
    if results['signals']:
        print("\nTop Signals:")
        for s in results['signals'][:5]:
            print(f"  {s['symbol']}: {s['primary_signal']} ({s['direction']}) - {s['conviction']:.0%}")
            print(f"    {s['thesis']}")
