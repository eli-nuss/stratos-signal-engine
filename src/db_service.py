"""
Database Service for Stratos Signal Engine

Handles storing and retrieving technical analysis data from Supabase.
"""

import os
import json
from typing import Dict, List, Optional, Any
from datetime import date, datetime
from dataclasses import dataclass, asdict
import pandas as pd
from supabase import create_client, Client
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


@dataclass
class DailyTechnicals:
    """Daily technical analysis data for an asset."""
    symbol: str
    date: str
    close: float
    
    # Returns
    return_1d: Optional[float] = None
    return_5d: Optional[float] = None
    return_21d: Optional[float] = None
    return_63d: Optional[float] = None
    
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
    droc_20: Optional[float] = None
    vel_ema_5: Optional[float] = None
    accel_ema_5: Optional[float] = None
    accel_turn_flag: Optional[bool] = None
    rsi_14: Optional[float] = None
    macd_histogram: Optional[float] = None
    
    # Volatility
    atr_pct: Optional[float] = None
    realized_vol_20: Optional[float] = None
    bb_width: Optional[float] = None
    bb_width_pctile: Optional[float] = None
    squeeze_flag: Optional[bool] = None
    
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
    
    # Attention
    attention_score: Optional[float] = None


@dataclass
class DailySignal:
    """A detected signal for an asset."""
    symbol: str
    date: str
    signal_type: str
    direction: str
    strength: float
    features: Dict[str, Any]
    ai_analysis: Optional[str] = None


class DatabaseService:
    """
    Service for interacting with Supabase database.
    
    Handles CRUD operations for:
    - daily_technicals: Technical indicator data
    - daily_signals: Detected signals
    - equity_daily_prices: Price data (read-only)
    """
    
    def __init__(self):
        """Initialize database connection."""
        self.supabase_url = os.getenv('SUPABASE_URL')
        self.supabase_key = os.getenv('SUPABASE_KEY')
        
        if not self.supabase_url or not self.supabase_key:
            raise ValueError(
                "Supabase credentials not found. "
                "Set SUPABASE_URL and SUPABASE_KEY environment variables."
            )
        
        self.client: Client = create_client(self.supabase_url, self.supabase_key)
    
    # =========================================================================
    # Price Data (Read-only)
    # =========================================================================
    
    def get_price_history(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit: int = 500
    ) -> pd.DataFrame:
        """
        Get price history for a symbol.
        
        Args:
            symbol: Stock/crypto symbol
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            limit: Maximum rows to return
            
        Returns:
            DataFrame with OHLCV data
        """
        query = self.client.table('equity_daily_prices').select('*').eq('symbol', symbol)
        
        if start_date:
            query = query.gte('date', start_date)
        if end_date:
            query = query.lte('date', end_date)
        
        query = query.order('date', desc=False).limit(limit)
        
        result = query.execute()
        
        if not result.data:
            return pd.DataFrame()
        
        df = pd.DataFrame(result.data)
        df['date'] = pd.to_datetime(df['date'])
        
        return df
    
    def get_all_symbols(self, asset_type: Optional[str] = None) -> List[str]:
        """
        Get all available symbols.
        
        Args:
            asset_type: Filter by asset type ('equity', 'crypto', etc.)
            
        Returns:
            List of symbol strings
        """
        query = self.client.table('equity_metadata').select('symbol')
        
        if asset_type:
            query = query.eq('asset_type', asset_type)
        
        result = query.execute()
        
        return [row['symbol'] for row in result.data]
    
    def get_benchmark_prices(
        self,
        benchmark_symbol: str = 'SPY',
        start_date: Optional[str] = None,
        limit: int = 500
    ) -> pd.DataFrame:
        """Get benchmark price data for relative strength calculations."""
        return self.get_price_history(benchmark_symbol, start_date=start_date, limit=limit)
    
    # =========================================================================
    # Technical Data
    # =========================================================================
    
    def upsert_technicals(self, technicals: DailyTechnicals) -> bool:
        """
        Insert or update technical data for a symbol/date.
        
        Args:
            technicals: DailyTechnicals dataclass
            
        Returns:
            True if successful
        """
        data = asdict(technicals)
        
        # Remove None values
        data = {k: v for k, v in data.items() if v is not None}
        
        try:
            self.client.table('daily_technicals').upsert(
                data,
                on_conflict='symbol,date'
            ).execute()
            return True
        except Exception as e:
            print(f"Error upserting technicals: {e}")
            return False
    
    def upsert_technicals_batch(self, technicals_list: List[DailyTechnicals]) -> int:
        """
        Batch upsert technical data.
        
        Args:
            technicals_list: List of DailyTechnicals dataclasses
            
        Returns:
            Number of successful upserts
        """
        data_list = []
        for t in technicals_list:
            data = asdict(t)
            data = {k: v for k, v in data.items() if v is not None}
            data_list.append(data)
        
        try:
            self.client.table('daily_technicals').upsert(
                data_list,
                on_conflict='symbol,date'
            ).execute()
            return len(data_list)
        except Exception as e:
            print(f"Error batch upserting technicals: {e}")
            return 0
    
    def get_technicals(
        self,
        symbol: str,
        date_str: Optional[str] = None,
        days_back: int = 1
    ) -> List[Dict]:
        """
        Get technical data for a symbol.
        
        Args:
            symbol: Stock/crypto symbol
            date_str: Specific date (YYYY-MM-DD) or None for latest
            days_back: Number of days to retrieve
            
        Returns:
            List of technical data dictionaries
        """
        query = self.client.table('daily_technicals').select('*').eq('symbol', symbol)
        
        if date_str:
            query = query.eq('date', date_str)
        
        query = query.order('date', desc=True).limit(days_back)
        
        result = query.execute()
        return result.data
    
    def get_top_attention_scores(
        self,
        date_str: str,
        limit: int = 50,
        min_score: float = 0
    ) -> List[Dict]:
        """
        Get assets with highest attention scores for a date.
        
        Args:
            date_str: Date (YYYY-MM-DD)
            limit: Maximum results
            min_score: Minimum attention score
            
        Returns:
            List of technical data dictionaries sorted by attention score
        """
        query = (
            self.client.table('daily_technicals')
            .select('*')
            .eq('date', date_str)
            .gte('attention_score', min_score)
            .order('attention_score', desc=True)
            .limit(limit)
        )
        
        result = query.execute()
        return result.data
    
    # =========================================================================
    # Signals
    # =========================================================================
    
    def insert_signal(self, signal: DailySignal) -> bool:
        """
        Insert a detected signal.
        
        Args:
            signal: DailySignal dataclass
            
        Returns:
            True if successful
        """
        data = asdict(signal)
        data['features'] = json.dumps(data['features'])
        
        try:
            self.client.table('daily_signals').upsert(
                data,
                on_conflict='symbol,date,signal_type'
            ).execute()
            return True
        except Exception as e:
            print(f"Error inserting signal: {e}")
            return False
    
    def insert_signals_batch(self, signals: List[DailySignal]) -> int:
        """
        Batch insert signals.
        
        Args:
            signals: List of DailySignal dataclasses
            
        Returns:
            Number of successful inserts
        """
        data_list = []
        for s in signals:
            data = asdict(s)
            data['features'] = json.dumps(data['features'])
            data_list.append(data)
        
        try:
            self.client.table('daily_signals').upsert(
                data_list,
                on_conflict='symbol,date,signal_type'
            ).execute()
            return len(data_list)
        except Exception as e:
            print(f"Error batch inserting signals: {e}")
            return 0
    
    def get_signals(
        self,
        date_str: Optional[str] = None,
        symbol: Optional[str] = None,
        signal_type: Optional[str] = None,
        direction: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict]:
        """
        Get signals with optional filters.
        
        Args:
            date_str: Filter by date
            symbol: Filter by symbol
            signal_type: Filter by signal type
            direction: Filter by direction ('bullish', 'bearish', 'neutral')
            limit: Maximum results
            
        Returns:
            List of signal dictionaries
        """
        query = self.client.table('daily_signals').select('*')
        
        if date_str:
            query = query.eq('date', date_str)
        if symbol:
            query = query.eq('symbol', symbol)
        if signal_type:
            query = query.eq('signal_type', signal_type)
        if direction:
            query = query.eq('direction', direction)
        
        query = query.order('strength', desc=True).limit(limit)
        
        result = query.execute()
        
        # Parse features JSON
        for row in result.data:
            if isinstance(row.get('features'), str):
                row['features'] = json.loads(row['features'])
        
        return result.data
    
    # =========================================================================
    # Schema Management
    # =========================================================================
    
    def create_tables_sql(self) -> str:
        """
        Generate SQL to create required tables.
        
        Returns:
            SQL string for table creation
        """
        return """
-- Daily Technicals Table
CREATE TABLE IF NOT EXISTS daily_technicals (
    id BIGSERIAL PRIMARY KEY,
    symbol VARCHAR(20) NOT NULL,
    date DATE NOT NULL,
    close DECIMAL(20,6),
    
    -- Returns
    return_1d DECIMAL(10,6),
    return_5d DECIMAL(10,6),
    return_21d DECIMAL(10,6),
    return_63d DECIMAL(10,6),
    
    -- Trend
    ma_dist_20 DECIMAL(10,6),
    ma_dist_50 DECIMAL(10,6),
    ma_dist_200 DECIMAL(10,6),
    ma_slope_20 DECIMAL(10,6),
    ma_slope_50 DECIMAL(10,6),
    trend_regime VARCHAR(20),
    
    -- Momentum
    roc_5 DECIMAL(10,6),
    roc_20 DECIMAL(10,6),
    roc_63 DECIMAL(10,6),
    droc_20 DECIMAL(10,6),
    vel_ema_5 DECIMAL(10,6),
    accel_ema_5 DECIMAL(10,6),
    accel_turn_flag BOOLEAN,
    rsi_14 DECIMAL(10,4),
    macd_histogram DECIMAL(10,6),
    
    -- Volatility
    atr_pct DECIMAL(10,6),
    realized_vol_20 DECIMAL(10,6),
    bb_width DECIMAL(10,6),
    bb_width_pctile DECIMAL(10,4),
    squeeze_flag BOOLEAN,
    
    -- Volume
    dollar_volume DECIMAL(20,2),
    rvol_20 DECIMAL(10,4),
    volume_z_60 DECIMAL(10,4),
    obv_slope_20 DECIMAL(10,6),
    
    -- Levels
    dist_52w_high DECIMAL(10,6),
    dist_52w_low DECIMAL(10,6),
    breakout_up_20 BOOLEAN,
    breakout_down_20 BOOLEAN,
    
    -- Relative Strength
    rs_vs_benchmark DECIMAL(10,6),
    rs_roc_20 DECIMAL(10,6),
    
    -- Attention
    attention_score DECIMAL(10,4),
    
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW(),
    
    UNIQUE(symbol, date)
);

CREATE INDEX IF NOT EXISTS idx_technicals_date ON daily_technicals(date);
CREATE INDEX IF NOT EXISTS idx_technicals_symbol ON daily_technicals(symbol);
CREATE INDEX IF NOT EXISTS idx_technicals_attention ON daily_technicals(date, attention_score DESC);

-- Daily Signals Table
CREATE TABLE IF NOT EXISTS daily_signals (
    id BIGSERIAL PRIMARY KEY,
    symbol VARCHAR(20) NOT NULL,
    date DATE NOT NULL,
    signal_type VARCHAR(50) NOT NULL,
    direction VARCHAR(10),
    strength DECIMAL(10,4),
    features JSONB,
    ai_analysis TEXT,
    created_at TIMESTAMP DEFAULT NOW(),
    
    UNIQUE(symbol, date, signal_type)
);

CREATE INDEX IF NOT EXISTS idx_signals_date ON daily_signals(date);
CREATE INDEX IF NOT EXISTS idx_signals_symbol ON daily_signals(symbol);
CREATE INDEX IF NOT EXISTS idx_signals_type ON daily_signals(signal_type);

-- Trigger for updated_at
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ language 'plpgsql';

DROP TRIGGER IF EXISTS update_daily_technicals_updated_at ON daily_technicals;
CREATE TRIGGER update_daily_technicals_updated_at
    BEFORE UPDATE ON daily_technicals
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();
"""


def features_to_technicals(symbol: str, date_str: str, features: Dict) -> DailyTechnicals:
    """
    Convert feature dictionary to DailyTechnicals dataclass.
    
    Args:
        symbol: Asset symbol
        date_str: Date string
        features: Dictionary of calculated features
        
    Returns:
        DailyTechnicals dataclass
    """
    return DailyTechnicals(
        symbol=symbol,
        date=date_str,
        close=features.get('close', 0),
        return_1d=features.get('return_1d'),
        return_5d=features.get('return_5d'),
        return_21d=features.get('return_21d'),
        return_63d=features.get('return_63d'),
        ma_dist_20=features.get('ma_dist_20'),
        ma_dist_50=features.get('ma_dist_50'),
        ma_dist_200=features.get('ma_dist_200'),
        ma_slope_20=features.get('ma_slope_20'),
        ma_slope_50=features.get('ma_slope_50'),
        trend_regime=features.get('trend_regime'),
        roc_5=features.get('roc_5'),
        roc_20=features.get('roc_20'),
        roc_63=features.get('roc_63'),
        droc_20=features.get('droc_20'),
        vel_ema_5=features.get('vel_ema_5'),
        accel_ema_5=features.get('accel_ema_5'),
        accel_turn_flag=features.get('accel_turn_up'),
        rsi_14=features.get('rsi_14'),
        macd_histogram=features.get('macd_histogram'),
        atr_pct=features.get('atr_pct'),
        realized_vol_20=features.get('realized_vol_20'),
        bb_width=features.get('bb_width'),
        bb_width_pctile=features.get('bb_width_pctile'),
        squeeze_flag=features.get('squeeze_flag'),
        dollar_volume=features.get('dollar_volume'),
        rvol_20=features.get('rvol_20'),
        volume_z_60=features.get('volume_z_60'),
        obv_slope_20=features.get('obv_slope_20'),
        dist_52w_high=features.get('dist_52w_high'),
        dist_52w_low=features.get('dist_52w_low'),
        breakout_up_20=features.get('breakout_up_20'),
        breakout_down_20=features.get('breakout_down_20'),
        rs_vs_benchmark=features.get('rs_vs_benchmark'),
        rs_roc_20=features.get('rs_roc_20'),
        attention_score=features.get('attention_score'),
    )
