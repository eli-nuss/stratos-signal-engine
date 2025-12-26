"""
Database Service v2 for Stratos Signal Engine

Improved version with:
- asset_id based keying (not symbol)
- Signal state machine with debouncing
- JSONB for AI output and score components
- Versioning support
"""

import os
import json
from typing import Dict, List, Optional, Any
from datetime import date, datetime, timedelta
from dataclasses import dataclass, asdict, field
from enum import Enum
import pandas as pd
from supabase import create_client, Client
from dotenv import load_dotenv

load_dotenv()


class SignalState(Enum):
    NEW = "new"
    ACTIVE = "active"
    ENDED = "ended"
    INVALIDATED = "invalidated"


class AssetType(Enum):
    EQUITY = "equity"
    CRYPTO = "crypto"
    COMMODITY = "commodity"
    FX = "fx"
    RATE = "rate"


@dataclass
class Asset:
    """Canonical asset representation."""
    asset_id: Optional[int] = None
    asset_type: str = "equity"
    symbol: str = ""
    name: Optional[str] = None
    sector: Optional[str] = None
    industry: Optional[str] = None
    exchange: Optional[str] = None
    
    # Vendor IDs
    alpha_vantage_symbol: Optional[str] = None
    coingecko_id: Optional[str] = None
    glassnode_asset: Optional[str] = None


@dataclass
class DailyTechnicalsV2:
    """Daily technical analysis data with versioning and ranks."""
    asset_id: int
    date: str
    close: float
    
    # Versioning
    feature_version: str = "2.0"
    calc_version: Optional[str] = None
    data_vendor: Optional[str] = None
    
    # Returns
    return_1d: Optional[float] = None
    return_5d: Optional[float] = None
    return_21d: Optional[float] = None
    return_63d: Optional[float] = None
    return_252d: Optional[float] = None
    
    # Trend
    ma_dist_20: Optional[float] = None
    ma_dist_50: Optional[float] = None
    ma_dist_200: Optional[float] = None
    ma_slope_20: Optional[float] = None
    ma_slope_50: Optional[float] = None
    trend_regime: Optional[str] = None
    
    # Momentum
    roc_5: Optional[float] = None
    roc_20: Optional[float] = None
    roc_63: Optional[float] = None
    roc_z_20: Optional[float] = None
    droc_20: Optional[float] = None
    droc_63: Optional[float] = None
    vel_ema_5: Optional[float] = None
    accel_ema_5: Optional[float] = None
    accel_z_20: Optional[float] = None
    accel_turn_up: Optional[bool] = None
    rsi_14: Optional[float] = None
    macd_histogram: Optional[float] = None
    
    # Volatility
    atr_pct: Optional[float] = None
    realized_vol_20: Optional[float] = None
    bb_width: Optional[float] = None
    bb_width_pctile: Optional[float] = None
    squeeze_flag: Optional[bool] = None
    squeeze_release: Optional[bool] = None
    
    # Volume
    dollar_volume: Optional[float] = None
    rvol_20: Optional[float] = None
    volume_z_60: Optional[float] = None
    obv_slope_20: Optional[float] = None
    
    # Levels
    dist_52w_high: Optional[float] = None
    dist_52w_low: Optional[float] = None
    breakout_up_20: Optional[bool] = None
    breakout_down_20: Optional[bool] = None
    
    # Relative Strength
    rs_vs_benchmark: Optional[float] = None
    rs_roc_20: Optional[float] = None
    rs_acceleration: Optional[float] = None
    
    # Cross-Sectional Ranks
    cs_rank_return_21d: Optional[float] = None
    cs_rank_roc_20: Optional[float] = None
    cs_rank_droc_20: Optional[float] = None
    cs_rank_rvol_20: Optional[float] = None
    cs_rank_attention_score: Optional[float] = None
    cs_unusualness: Optional[float] = None
    
    # Attention Score with Components
    attention_score: Optional[float] = None
    attention_score_components: Optional[Dict] = None


@dataclass
class DailySignalV2:
    """Signal with state machine and structured AI output."""
    asset_id: int
    signal_type: str
    triggered_at: str
    direction: str
    
    # State Machine
    state: str = SignalState.NEW.value
    ended_at: Optional[str] = None
    cooldown_until: Optional[str] = None
    invalidation_reason: Optional[str] = None
    
    # Signal Details
    strength: Optional[float] = None
    attention_score_at_trigger: Optional[float] = None
    features_at_trigger: Dict = field(default_factory=dict)
    
    # AI Analysis (structured)
    ai_analysis_json: Optional[Dict] = None
    ai_model: Optional[str] = None
    ai_prompt_version: Optional[str] = None
    ai_tokens_in: Optional[int] = None
    ai_tokens_out: Optional[int] = None
    ai_latency_ms: Optional[int] = None
    
    # Extracted AI fields
    ai_conviction: Optional[float] = None
    ai_thesis: Optional[str] = None
    ai_primary_signal: Optional[str] = None
    
    # Versioning
    signal_version: str = "2.0"


class DatabaseServiceV2:
    """
    Enhanced database service with:
    - Asset registry with canonical IDs
    - Signal state machine
    - Debouncing logic
    - Versioned storage
    """
    
    # Cooldown periods by signal type (days)
    COOLDOWN_PERIODS = {
        'squeeze_release': 10,
        'breakout_participation': 14,
        'momentum_inflection': 21,
        'trend_ignition': 14,
        'rs_breakout': 14,
        'volatility_shock': 5,
        'exhaustion': 21,
        'trend_breakdown': 21,
    }
    
    def __init__(self):
        """Initialize database connection."""
        self.supabase_url = os.getenv('SUPABASE_URL')
        self.supabase_key = os.getenv('SUPABASE_KEY')
        
        if not self.supabase_url or not self.supabase_key:
            raise ValueError("SUPABASE_URL and SUPABASE_KEY must be set")
        
        self.client: Client = create_client(self.supabase_url, self.supabase_key)
        self._asset_cache: Dict[str, int] = {}  # symbol -> asset_id cache
    
    # =========================================================================
    # Asset Management
    # =========================================================================
    
    def get_or_create_asset(
        self,
        symbol: str,
        asset_type: str = "equity",
        name: Optional[str] = None,
        **kwargs
    ) -> int:
        """
        Get existing asset_id or create new asset.
        
        Args:
            symbol: Asset symbol
            asset_type: Type of asset (equity, crypto, etc.)
            name: Optional asset name
            **kwargs: Additional asset fields
            
        Returns:
            asset_id
        """
        cache_key = f"{asset_type}:{symbol}"
        
        # Check cache first
        if cache_key in self._asset_cache:
            return self._asset_cache[cache_key]
        
        # Try to find existing
        result = self.client.table('assets').select('asset_id').eq(
            'asset_type', asset_type
        ).eq('symbol', symbol).execute()
        
        if result.data:
            asset_id = result.data[0]['asset_id']
            self._asset_cache[cache_key] = asset_id
            return asset_id
        
        # Create new asset
        data = {
            'asset_type': asset_type,
            'symbol': symbol,
            'name': name,
            **{k: v for k, v in kwargs.items() if v is not None}
        }
        
        result = self.client.table('assets').insert(data).execute()
        asset_id = result.data[0]['asset_id']
        self._asset_cache[cache_key] = asset_id
        
        return asset_id
    
    def get_asset_by_symbol(
        self,
        symbol: str,
        asset_type: str = "equity"
    ) -> Optional[Asset]:
        """Get asset by symbol."""
        result = self.client.table('assets').select('*').eq(
            'asset_type', asset_type
        ).eq('symbol', symbol).execute()
        
        if not result.data:
            return None
        
        return Asset(**result.data[0])
    
    # =========================================================================
    # Technicals Storage
    # =========================================================================
    
    def save_technicals(
        self,
        technicals: DailyTechnicalsV2,
        upsert: bool = True
    ) -> bool:
        """
        Save daily technicals to database.
        
        Args:
            technicals: DailyTechnicalsV2 object
            upsert: If True, update existing record
            
        Returns:
            Success status
        """
        data = asdict(technicals)
        
        # Convert attention_score_components to JSON string if needed
        if data.get('attention_score_components'):
            data['attention_score_components'] = json.dumps(data['attention_score_components'])
        
        # Remove None values
        data = {k: v for k, v in data.items() if v is not None}
        
        try:
            if upsert:
                self.client.table('daily_technicals_v2').upsert(
                    data,
                    on_conflict='asset_id,date,feature_version'
                ).execute()
            else:
                self.client.table('daily_technicals_v2').insert(data).execute()
            return True
        except Exception as e:
            print(f"Error saving technicals: {e}")
            return False
    
    def save_technicals_batch(
        self,
        technicals_list: List[DailyTechnicalsV2]
    ) -> int:
        """
        Save multiple technicals records in batch.
        
        Returns:
            Number of records saved
        """
        if not technicals_list:
            return 0
        
        data_list = []
        for tech in technicals_list:
            data = asdict(tech)
            if data.get('attention_score_components'):
                data['attention_score_components'] = json.dumps(data['attention_score_components'])
            data = {k: v for k, v in data.items() if v is not None}
            data_list.append(data)
        
        try:
            self.client.table('daily_technicals_v2').upsert(
                data_list,
                on_conflict='asset_id,date,feature_version'
            ).execute()
            return len(data_list)
        except Exception as e:
            print(f"Error saving technicals batch: {e}")
            return 0
    
    # =========================================================================
    # Signal Management with State Machine
    # =========================================================================
    
    def create_signal(
        self,
        signal: DailySignalV2,
        check_cooldown: bool = True
    ) -> Optional[int]:
        """
        Create a new signal with cooldown checking.
        
        Args:
            signal: DailySignalV2 object
            check_cooldown: If True, skip if in cooldown period
            
        Returns:
            Signal ID if created, None if skipped
        """
        if check_cooldown and self._is_in_cooldown(
            signal.asset_id, 
            signal.signal_type,
            signal.triggered_at
        ):
            return None
        
        data = asdict(signal)
        
        # Convert dicts to JSON
        if data.get('features_at_trigger'):
            data['features_at_trigger'] = json.dumps(data['features_at_trigger'])
        if data.get('ai_analysis_json'):
            data['ai_analysis_json'] = json.dumps(data['ai_analysis_json'])
        
        # Remove None values
        data = {k: v for k, v in data.items() if v is not None}
        
        try:
            result = self.client.table('daily_signals_v2').insert(data).execute()
            return result.data[0]['id']
        except Exception as e:
            print(f"Error creating signal: {e}")
            return None
    
    def _is_in_cooldown(
        self,
        asset_id: int,
        signal_type: str,
        check_date: str
    ) -> bool:
        """Check if asset is in cooldown for this signal type."""
        result = self.client.table('daily_signals_v2').select(
            'cooldown_until'
        ).eq('asset_id', asset_id).eq(
            'signal_type', signal_type
        ).gte('cooldown_until', check_date).execute()
        
        return len(result.data) > 0
    
    def update_signal_state(
        self,
        signal_id: int,
        new_state: SignalState,
        reason: Optional[str] = None
    ) -> bool:
        """
        Update signal state and record history.
        
        Args:
            signal_id: Signal ID
            new_state: New state
            reason: Optional reason for state change
            
        Returns:
            Success status
        """
        try:
            # Get current state
            current = self.client.table('daily_signals_v2').select(
                'state', 'signal_type', 'triggered_at'
            ).eq('id', signal_id).execute()
            
            if not current.data:
                return False
            
            old_state = current.data[0]['state']
            signal_type = current.data[0]['signal_type']
            triggered_at = current.data[0]['triggered_at']
            
            # Calculate cooldown
            cooldown_days = self.COOLDOWN_PERIODS.get(signal_type, 14)
            triggered_date = datetime.strptime(triggered_at, '%Y-%m-%d')
            cooldown_until = (triggered_date + timedelta(days=cooldown_days)).strftime('%Y-%m-%d')
            
            # Update signal
            update_data = {
                'state': new_state.value,
                'updated_at': datetime.now().isoformat()
            }
            
            if new_state in [SignalState.ENDED, SignalState.INVALIDATED]:
                update_data['ended_at'] = date.today().isoformat()
                update_data['cooldown_until'] = cooldown_until
            
            if reason:
                update_data['invalidation_reason'] = reason
            
            self.client.table('daily_signals_v2').update(
                update_data
            ).eq('id', signal_id).execute()
            
            # Record history
            self.client.table('signal_state_history').insert({
                'signal_id': signal_id,
                'old_state': old_state,
                'new_state': new_state.value,
                'reason': reason
            }).execute()
            
            return True
            
        except Exception as e:
            print(f"Error updating signal state: {e}")
            return False
    
    def get_active_signals(
        self,
        asset_type: Optional[str] = None,
        signal_type: Optional[str] = None
    ) -> List[Dict]:
        """Get all active signals."""
        query = self.client.table('daily_signals_v2').select(
            '*, assets(symbol, name, asset_type)'
        ).in_('state', ['new', 'active'])
        
        if signal_type:
            query = query.eq('signal_type', signal_type)
        
        result = query.order('triggered_at', desc=True).execute()
        
        signals = []
        for row in result.data:
            if asset_type and row.get('assets', {}).get('asset_type') != asset_type:
                continue
            signals.append(row)
        
        return signals
    
    def get_signals_needing_update(self, check_date: str) -> List[Dict]:
        """
        Get active signals that need state evaluation.
        
        Returns signals that are:
        - In 'new' state (need to transition to 'active')
        - In 'active' state (need invalidation check)
        """
        result = self.client.table('daily_signals_v2').select(
            '*, assets(symbol, asset_type)'
        ).in_('state', ['new', 'active']).execute()
        
        return result.data
    
    def transition_new_to_active(self) -> int:
        """
        Transition all 'new' signals to 'active' (typically run at end of day).
        
        Returns:
            Number of signals transitioned
        """
        result = self.client.table('daily_signals_v2').select('id').eq(
            'state', 'new'
        ).execute()
        
        count = 0
        for row in result.data:
            if self.update_signal_state(row['id'], SignalState.ACTIVE):
                count += 1
        
        return count
    
    # =========================================================================
    # Signal Invalidation Logic
    # =========================================================================
    
    def check_signal_invalidation(
        self,
        signal_id: int,
        current_features: Dict
    ) -> Optional[str]:
        """
        Check if a signal should be invalidated based on current features.
        
        Args:
            signal_id: Signal ID
            current_features: Current technical features
            
        Returns:
            Invalidation reason if should invalidate, None otherwise
        """
        # Get signal details
        result = self.client.table('daily_signals_v2').select(
            'signal_type', 'direction', 'features_at_trigger'
        ).eq('id', signal_id).execute()
        
        if not result.data:
            return None
        
        signal = result.data[0]
        signal_type = signal['signal_type']
        direction = signal['direction']
        trigger_features = json.loads(signal['features_at_trigger']) if isinstance(
            signal['features_at_trigger'], str
        ) else signal['features_at_trigger']
        
        # Invalidation rules by signal type
        if signal_type == 'momentum_inflection':
            # Invalidate if makes new low or momentum turns negative again
            if current_features.get('droc_20', 0) < 0:
                return "Momentum acceleration turned negative"
            if current_features.get('dist_52w_low', 0) < trigger_features.get('dist_52w_low', 0) - 0.05:
                return "Made new lows below trigger level"
        
        elif signal_type == 'squeeze_release':
            # Invalidate if price falls back into squeeze
            if current_features.get('squeeze_flag', False):
                return "Price returned to compression"
        
        elif signal_type == 'breakout_participation':
            # Invalidate if falls back below breakout level
            if current_features.get('breakout_down_20', False):
                return "Price broke down below range"
        
        elif signal_type == 'trend_ignition':
            # Invalidate if trend regime deteriorates
            bad_regimes = ['downtrend', 'strong_downtrend']
            if current_features.get('trend_regime') in bad_regimes:
                return "Trend regime deteriorated"
        
        elif signal_type == 'exhaustion':
            # End if momentum normalizes
            if current_features.get('droc_20', 0) > 0:
                return "Momentum recovered"
        
        elif signal_type == 'trend_breakdown':
            # End if price recovers above MA50
            if current_features.get('ma_dist_50', 0) > 0:
                return "Price recovered above MA50"
        
        return None
    
    # =========================================================================
    # Query Methods
    # =========================================================================
    
    def get_daily_digest(self, date_str: Optional[str] = None) -> List[Dict]:
        """Get new signals for daily digest."""
        if date_str is None:
            date_str = date.today().isoformat()
        
        result = self.client.table('daily_signals_v2').select(
            '*, assets(symbol, name, asset_type, sector)'
        ).eq('state', 'new').eq('triggered_at', date_str).order(
            'ai_conviction', desc=True
        ).execute()
        
        return result.data
    
    def get_top_attention(
        self,
        date_str: Optional[str] = None,
        asset_type: Optional[str] = None,
        limit: int = 50
    ) -> List[Dict]:
        """Get top assets by attention score."""
        query = self.client.table('daily_technicals_v2').select(
            '*, assets(symbol, name, asset_type, sector)'
        )
        
        if date_str:
            query = query.eq('date', date_str)
        
        result = query.order('attention_score', desc=True).limit(limit).execute()
        
        if asset_type:
            return [r for r in result.data if r.get('assets', {}).get('asset_type') == asset_type]
        
        return result.data
    
    def get_signal_performance(
        self,
        signal_type: Optional[str] = None,
        days_back: int = 90
    ) -> pd.DataFrame:
        """
        Get signal performance statistics.
        
        Returns DataFrame with forward returns by signal type.
        """
        cutoff = (date.today() - timedelta(days=days_back)).isoformat()
        
        query = self.client.table('signal_validation_stats').select(
            '*, daily_signals_v2(signal_type, direction)'
        ).gte('daily_signals_v2.triggered_at', cutoff)
        
        if signal_type:
            query = query.eq('daily_signals_v2.signal_type', signal_type)
        
        result = query.execute()
        
        if not result.data:
            return pd.DataFrame()
        
        return pd.DataFrame(result.data)


# Convenience function for backward compatibility
def features_to_technicals_v2(
    features: Dict,
    asset_id: int,
    feature_version: str = "2.0",
    calc_version: Optional[str] = None
) -> DailyTechnicalsV2:
    """Convert feature dictionary to DailyTechnicalsV2 object."""
    return DailyTechnicalsV2(
        asset_id=asset_id,
        date=features.get('date', date.today().isoformat()),
        close=features.get('close', 0),
        feature_version=feature_version,
        calc_version=calc_version,
        
        # Returns
        return_1d=features.get('return_1d'),
        return_5d=features.get('return_5d'),
        return_21d=features.get('return_21d'),
        return_63d=features.get('return_63d'),
        return_252d=features.get('return_252d'),
        
        # Trend
        ma_dist_20=features.get('ma_dist_20'),
        ma_dist_50=features.get('ma_dist_50'),
        ma_dist_200=features.get('ma_dist_200'),
        ma_slope_20=features.get('ma_slope_20'),
        ma_slope_50=features.get('ma_slope_50'),
        trend_regime=features.get('trend_regime'),
        
        # Momentum
        roc_5=features.get('roc_5'),
        roc_20=features.get('roc_20'),
        roc_63=features.get('roc_63'),
        roc_z_20=features.get('roc_z_20'),
        droc_20=features.get('droc_20'),
        droc_63=features.get('droc_63'),
        vel_ema_5=features.get('vel_ema_5'),
        accel_ema_5=features.get('accel_ema_5'),
        accel_z_20=features.get('accel_z_20'),
        accel_turn_up=features.get('accel_turn_up'),
        rsi_14=features.get('rsi_14'),
        macd_histogram=features.get('macd_histogram'),
        
        # Volatility
        atr_pct=features.get('atr_pct'),
        realized_vol_20=features.get('realized_vol_20'),
        bb_width=features.get('bb_width'),
        bb_width_pctile=features.get('bb_width_pctile'),
        squeeze_flag=features.get('squeeze_flag'),
        squeeze_release=features.get('squeeze_release'),
        
        # Volume
        dollar_volume=features.get('dollar_volume'),
        rvol_20=features.get('rvol_20'),
        volume_z_60=features.get('volume_z_60'),
        obv_slope_20=features.get('obv_slope_20'),
        
        # Levels
        dist_52w_high=features.get('dist_52w_high'),
        dist_52w_low=features.get('dist_52w_low'),
        breakout_up_20=features.get('breakout_up_20'),
        breakout_down_20=features.get('breakout_down_20'),
        
        # Relative Strength
        rs_vs_benchmark=features.get('rs_vs_benchmark'),
        rs_roc_20=features.get('rs_roc_20'),
        rs_acceleration=features.get('rs_acceleration'),
        
        # Cross-Sectional Ranks
        cs_rank_return_21d=features.get('cs_rank_return_21d'),
        cs_rank_roc_20=features.get('cs_rank_roc_20'),
        cs_rank_droc_20=features.get('cs_rank_droc_20'),
        cs_rank_rvol_20=features.get('cs_rank_rvol_20'),
        cs_rank_attention_score=features.get('cs_rank_attention_score'),
        cs_unusualness=features.get('cs_unusualness'),
        
        # Attention
        attention_score=features.get('attention_score'),
        attention_score_components=features.get('attention_score_components'),
    )
