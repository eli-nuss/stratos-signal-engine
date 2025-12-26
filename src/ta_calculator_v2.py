"""
Stratos Signal Engine - Technical Analysis Calculator v2

Enhanced TA calculator implementing the refined signal strategy:
- Family A: Returns & Trend State
- Family B: Momentum & Inflection (Druckenmiller-style velocity/acceleration)
- Family C: Volatility & Regime
- Family D: Volume & Participation
- Family E: Levels & Breakouts
- Family F: Relative Strength

Designed for medium to long-term setups with focus on:
- Cross-sectional unusualness (not just thresholds)
- Regime awareness
- Multi-horizon features
- Normalized & comparable metrics
"""

import pandas as pd
import numpy as np
from ta.trend import SMAIndicator, EMAIndicator
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands, AverageTrueRange, KeltnerChannel
from typing import Dict, Optional, List, Tuple
from datetime import datetime, date
from dataclasses import dataclass
from enum import Enum


class TrendRegime(Enum):
    STRONG_UPTREND = "strong_uptrend"
    UPTREND = "uptrend"
    SIDEWAYS = "sideways"
    DOWNTREND = "downtrend"
    STRONG_DOWNTREND = "strong_downtrend"


@dataclass
class AttentionSignal:
    """Represents an attention-worthy signal."""
    signal_type: str
    direction: str  # 'bullish', 'bearish', 'neutral'
    strength: float  # 0-1
    description: str
    features: Dict


class TACalculatorV2:
    """
    Enhanced Technical Analysis Calculator for the Stratos Signal Engine.
    
    Implements the Druckenmiller-style approach focusing on:
    - Velocity and acceleration of momentum (not just levels)
    - Volatility compression → expansion setups
    - Relative strength inflections
    - Multi-horizon analysis
    """
    
    # Standard windows for multi-horizon analysis
    RETURN_WINDOWS = [1, 5, 21, 63, 252]
    MA_WINDOWS = [20, 50, 200]
    ROC_WINDOWS = [5, 10, 20, 63]
    VOL_WINDOWS = [10, 20, 60]
    
    def __init__(self, benchmark_df: Optional[pd.DataFrame] = None):
        """
        Initialize the calculator.
        
        Args:
            benchmark_df: Optional DataFrame with benchmark prices (e.g., SPY, BTC)
                         Must have 'date' and 'close' columns
        """
        self.benchmark_df = benchmark_df
        self.required_columns = ['date', 'open', 'high', 'low', 'close', 'volume']
    
    def calculate_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate all technical features for a DataFrame of price data.
        
        Args:
            df: DataFrame with columns: date, open, high, low, close, volume
            
        Returns:
            DataFrame with all calculated features
        """
        df = df.copy()
        
        # Convert to numeric types
        for col in ['open', 'high', 'low', 'close', 'volume']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Sort by date ascending
        df = df.sort_values('date').reset_index(drop=True)
        
        # Calculate all feature families
        df = self._calculate_returns_and_trend(df)
        df = self._calculate_momentum_and_inflection(df)
        df = self._calculate_volatility_regime(df)
        df = self._calculate_volume_participation(df)
        df = self._calculate_levels_breakouts(df)
        
        if self.benchmark_df is not None:
            df = self._calculate_relative_strength(df)
        
        # Calculate attention signals
        df = self._calculate_attention_signals(df)
        
        return df
    
    # =========================================================================
    # Family A: Returns & Trend State
    # =========================================================================
    
    def _calculate_returns_and_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate returns and trend state features."""
        close = df['close']
        
        # Log returns over multiple horizons
        for window in self.RETURN_WINDOWS:
            if len(df) >= window:
                df[f'return_{window}d'] = np.log(close / close.shift(window))
            else:
                df[f'return_{window}d'] = np.nan
        
        # Drawdown from rolling peak
        for window in [20, 63, 252]:
            if len(df) >= window:
                rolling_max = close.rolling(window=window, min_periods=1).max()
                df[f'drawdown_{window}d'] = (close - rolling_max) / rolling_max
            else:
                df[f'drawdown_{window}d'] = np.nan
        
        # Moving averages and distances
        for window in self.MA_WINDOWS:
            if len(df) >= window:
                sma = SMAIndicator(close=close, window=window)
                df[f'sma_{window}'] = sma.sma_indicator()
                df[f'ma_dist_{window}'] = (close - df[f'sma_{window}']) / df[f'sma_{window}']
                
                # MA slope (linear regression over last 10 periods)
                df[f'ma_slope_{window}'] = df[f'sma_{window}'].rolling(window=10).apply(
                    lambda x: np.polyfit(range(len(x)), x, 1)[0] / x.iloc[-1] if len(x) == 10 else np.nan,
                    raw=False
                )
            else:
                df[f'sma_{window}'] = np.nan
                df[f'ma_dist_{window}'] = np.nan
                df[f'ma_slope_{window}'] = np.nan
        
        # Trend regime classification
        df['trend_regime'] = self._classify_trend_regime(df)
        
        # Trend flags
        df['above_ma200'] = close > df['sma_200']
        df['ma50_above_ma200'] = df['sma_50'] > df['sma_200']
        df['price_above_rising_ma50'] = (close > df['sma_50']) & (df['ma_slope_50'] > 0)
        
        return df
    
    def _classify_trend_regime(self, df: pd.DataFrame) -> pd.Series:
        """Classify trend regime based on MA relationships and slopes."""
        regimes = []
        
        for idx in range(len(df)):
            row = df.iloc[idx]
            close = row['close']
            
            # Get MA values (handle NaN)
            ma50 = row.get('sma_50', np.nan)
            ma200 = row.get('sma_200', np.nan)
            slope50 = row.get('ma_slope_50', np.nan)
            slope200 = row.get('ma_slope_200', np.nan)
            
            if pd.isna(ma200):
                regimes.append(TrendRegime.SIDEWAYS.value)
                continue
            
            # Strong uptrend: price > MA50 > MA200, both rising
            if (close > ma50 > ma200 and 
                not pd.isna(slope50) and slope50 > 0 and
                not pd.isna(slope200) and slope200 > 0):
                regimes.append(TrendRegime.STRONG_UPTREND.value)
            
            # Uptrend: price > MA200, MA50 > MA200
            elif close > ma200 and ma50 > ma200:
                regimes.append(TrendRegime.UPTREND.value)
            
            # Strong downtrend: price < MA50 < MA200, both falling
            elif (close < ma50 < ma200 and
                  not pd.isna(slope50) and slope50 < 0 and
                  not pd.isna(slope200) and slope200 < 0):
                regimes.append(TrendRegime.STRONG_DOWNTREND.value)
            
            # Downtrend: price < MA200, MA50 < MA200
            elif close < ma200 and ma50 < ma200:
                regimes.append(TrendRegime.DOWNTREND.value)
            
            # Sideways
            else:
                regimes.append(TrendRegime.SIDEWAYS.value)
        
        return pd.Series(regimes, index=df.index)
    
    # =========================================================================
    # Family B: Momentum & Inflection (Druckenmiller-style)
    # =========================================================================
    
    def _calculate_momentum_and_inflection(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate momentum and inflection features including velocity/acceleration."""
        close = df['close']
        
        # Rate of Change (ROC) over multiple horizons
        for window in self.ROC_WINDOWS:
            if len(df) >= window:
                df[f'roc_{window}'] = close.pct_change(periods=window)
                
                # Z-scored ROC for cross-asset comparison
                roc_std = df[f'roc_{window}'].rolling(window=60, min_periods=20).std()
                df[f'roc_z_{window}'] = df[f'roc_{window}'] / roc_std
                
                # Delta ROC (acceleration of ROC) - the Druckenmiller feature
                df[f'droc_{window}'] = df[f'roc_{window}'].diff()
            else:
                df[f'roc_{window}'] = np.nan
                df[f'roc_z_{window}'] = np.nan
                df[f'droc_{window}'] = np.nan
        
        # Velocity and Acceleration (log-return based)
        # Velocity = smoothed log returns
        log_returns = np.log(close / close.shift(1))
        df['log_return'] = log_returns
        
        for span in [5, 10]:
            df[f'vel_ema_{span}'] = log_returns.ewm(span=span, adjust=False).mean()
            df[f'accel_ema_{span}'] = df[f'vel_ema_{span}'].diff()
        
        # Normalized velocity and acceleration
        return_std_20 = log_returns.rolling(window=20).std()
        df['vel_z_20'] = df['vel_ema_5'] / return_std_20
        df['accel_z_20'] = df['accel_ema_5'] / return_std_20
        
        # Acceleration turn flag (key inflection signal)
        df['accel_turn_up'] = (df['accel_ema_5'] > 0) & (df['accel_ema_5'].shift(1) <= 0)
        df['accel_turn_down'] = (df['accel_ema_5'] < 0) & (df['accel_ema_5'].shift(1) >= 0)
        
        # Traditional momentum indicators (keep but don't over-rely)
        if len(df) >= 14:
            rsi = RSIIndicator(close=close, window=14)
            df['rsi_14'] = rsi.rsi()
        else:
            df['rsi_14'] = np.nan
        
        # MACD
        if len(df) >= 26:
            ema_12 = EMAIndicator(close=close, window=12).ema_indicator()
            ema_26 = EMAIndicator(close=close, window=26).ema_indicator()
            df['macd_line'] = ema_12 - ema_26
            df['macd_signal'] = df['macd_line'].ewm(span=9, adjust=False).mean()
            df['macd_histogram'] = df['macd_line'] - df['macd_signal']
            
            # MACD histogram slope (inflection proxy)
            df['macd_hist_slope'] = df['macd_histogram'].diff()
        else:
            df['macd_line'] = np.nan
            df['macd_signal'] = np.nan
            df['macd_histogram'] = np.nan
            df['macd_hist_slope'] = np.nan
        
        return df
    
    # =========================================================================
    # Family C: Volatility & Regime
    # =========================================================================
    
    def _calculate_volatility_regime(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate volatility and regime features."""
        close = df['close']
        high = df['high']
        low = df['low']
        
        # ATR and ATR%
        if len(df) >= 14:
            atr = AverageTrueRange(high=high, low=low, close=close, window=14)
            df['atr_14'] = atr.average_true_range()
            df['atr_pct'] = df['atr_14'] / close
        else:
            df['atr_14'] = np.nan
            df['atr_pct'] = np.nan
        
        # Realized volatility over multiple windows
        log_returns = np.log(close / close.shift(1))
        for window in self.VOL_WINDOWS:
            if len(df) >= window:
                df[f'realized_vol_{window}'] = log_returns.rolling(window=window).std() * np.sqrt(252)
            else:
                df[f'realized_vol_{window}'] = np.nan
        
        # Volatility of volatility
        if len(df) >= 60:
            df['vol_of_vol'] = df['realized_vol_20'].rolling(window=60).std()
        else:
            df['vol_of_vol'] = np.nan
        
        # Bollinger Bands
        if len(df) >= 20:
            bb = BollingerBands(close=close, window=20, window_dev=2)
            df['bb_upper'] = bb.bollinger_hband()
            df['bb_middle'] = bb.bollinger_mavg()
            df['bb_lower'] = bb.bollinger_lband()
            df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
            df['bb_pct'] = bb.bollinger_pband()
            
            # BB width percentile (key attention filter)
            if len(df) >= 252:
                df['bb_width_pctile'] = df['bb_width'].rolling(window=252).apply(
                    lambda x: (x.iloc[-1] <= x).sum() / len(x) * 100 if len(x) == 252 else np.nan,
                    raw=False
                )
            else:
                df['bb_width_pctile'] = df['bb_width'].rolling(window=len(df)).apply(
                    lambda x: (x.iloc[-1] <= x).sum() / len(x) * 100,
                    raw=False
                )
            
            # ATR percentile
            if len(df) >= 252:
                df['atr_pctile'] = df['atr_pct'].rolling(window=252).apply(
                    lambda x: (x.iloc[-1] <= x).sum() / len(x) * 100 if len(x) == 252 else np.nan,
                    raw=False
                )
            else:
                df['atr_pctile'] = np.nan
        else:
            df['bb_upper'] = np.nan
            df['bb_middle'] = np.nan
            df['bb_lower'] = np.nan
            df['bb_width'] = np.nan
            df['bb_pct'] = np.nan
            df['bb_width_pctile'] = np.nan
            df['atr_pctile'] = np.nan
        
        # Squeeze detection (BB inside Keltner OR BB width < 10th percentile)
        if len(df) >= 20:
            try:
                kc = KeltnerChannel(high=high, low=low, close=close, window=20)
                kc_upper = kc.keltner_channel_hband()
                kc_lower = kc.keltner_channel_lband()
                df['squeeze_keltner'] = (df['bb_upper'] < kc_upper) & (df['bb_lower'] > kc_lower)
            except:
                df['squeeze_keltner'] = False
            
            df['squeeze_pctile'] = df['bb_width_pctile'] < 10
            df['squeeze_flag'] = df['squeeze_keltner'] | df['squeeze_pctile']
            
            # Squeeze release (was squeezed, now not)
            df['squeeze_release'] = df['squeeze_flag'].shift(1) & ~df['squeeze_flag']
        else:
            df['squeeze_keltner'] = False
            df['squeeze_pctile'] = False
            df['squeeze_flag'] = False
            df['squeeze_release'] = False
        
        return df
    
    # =========================================================================
    # Family D: Volume & Participation
    # =========================================================================
    
    def _calculate_volume_participation(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate volume and participation features."""
        close = df['close']
        volume = df['volume']
        
        # Dollar volume (comparable across assets)
        df['dollar_volume'] = close * volume
        
        # Volume moving averages
        if len(df) >= 20:
            df['volume_sma_20'] = volume.rolling(window=20).mean()
            df['dollar_volume_sma_20'] = df['dollar_volume'].rolling(window=20).mean()
            
            # Relative volume (RVOL)
            df['rvol_20'] = volume / df['volume_sma_20']
        else:
            df['volume_sma_20'] = np.nan
            df['dollar_volume_sma_20'] = np.nan
            df['rvol_20'] = np.nan
        
        # Volume z-score
        if len(df) >= 60:
            vol_mean = volume.rolling(window=60).mean()
            vol_std = volume.rolling(window=60).std()
            df['volume_z_60'] = (volume - vol_mean) / vol_std
        else:
            df['volume_z_60'] = np.nan
        
        # On-Balance Volume (OBV)
        df['obv'] = (np.sign(close.diff()) * volume).fillna(0).cumsum()
        
        # OBV slope (20-day)
        if len(df) >= 20:
            df['obv_slope_20'] = df['obv'].rolling(window=20).apply(
                lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) == 20 else np.nan,
                raw=False
            )
        else:
            df['obv_slope_20'] = np.nan
        
        # OBV divergence detection
        # Bearish: price making new high but OBV not
        if len(df) >= 20:
            price_high_20 = close.rolling(window=20).max()
            obv_high_20 = df['obv'].rolling(window=20).max()
            
            df['obv_bearish_div'] = (close >= price_high_20 * 0.99) & (df['obv'] < obv_high_20 * 0.95)
            df['obv_bullish_div'] = (close <= close.rolling(window=20).min() * 1.01) & (df['obv'] > df['obv'].rolling(window=20).min() * 1.05)
        else:
            df['obv_bearish_div'] = False
            df['obv_bullish_div'] = False
        
        # Illiquidity proxy (Amihud)
        df['illiquidity'] = np.abs(df['log_return']) / df['dollar_volume']
        df['illiquidity'] = df['illiquidity'].replace([np.inf, -np.inf], np.nan)
        
        return df
    
    # =========================================================================
    # Family E: Levels & Breakouts
    # =========================================================================
    
    def _calculate_levels_breakouts(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate levels and breakout features."""
        close = df['close']
        high = df['high']
        low = df['low']
        
        # Donchian channels
        for window in [20, 55]:
            if len(df) >= window:
                df[f'donchian_high_{window}'] = high.rolling(window=window).max()
                df[f'donchian_low_{window}'] = low.rolling(window=window).min()
            else:
                df[f'donchian_high_{window}'] = np.nan
                df[f'donchian_low_{window}'] = np.nan
        
        # 52-week high/low distance
        if len(df) >= 252:
            high_52w = high.rolling(window=252).max()
            low_52w = low.rolling(window=252).min()
            df['dist_52w_high'] = (close - high_52w) / high_52w
            df['dist_52w_low'] = (close - low_52w) / low_52w
        else:
            df['dist_52w_high'] = np.nan
            df['dist_52w_low'] = np.nan
        
        # Breakout flags
        if len(df) >= 21:
            # Breakout up: close > yesterday's 20-day high
            df['breakout_up_20'] = close > df['donchian_high_20'].shift(1)
            df['breakout_down_20'] = close < df['donchian_low_20'].shift(1)
            
            # Confirmed breakout (with volume or volatility expansion)
            df['breakout_confirmed_up'] = df['breakout_up_20'] & ((df['rvol_20'] > 1.5) | df['squeeze_release'])
            df['breakout_confirmed_down'] = df['breakout_down_20'] & ((df['rvol_20'] > 1.5) | df['squeeze_release'])
        else:
            df['breakout_up_20'] = False
            df['breakout_down_20'] = False
            df['breakout_confirmed_up'] = False
            df['breakout_confirmed_down'] = False
        
        # Gap detection (for equities)
        df['gap_pct'] = (df['open'] - close.shift(1)) / close.shift(1)
        df['gap_up'] = df['gap_pct'] > 0.02  # 2% gap up
        df['gap_down'] = df['gap_pct'] < -0.02  # 2% gap down
        
        return df
    
    # =========================================================================
    # Family F: Relative Strength
    # =========================================================================
    
    def _calculate_relative_strength(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate relative strength vs benchmark."""
        if self.benchmark_df is None:
            return df
        
        # Merge benchmark data
        benchmark = self.benchmark_df[['date', 'close']].copy()
        benchmark.columns = ['date', 'benchmark_close']
        
        df = df.merge(benchmark, on='date', how='left')
        
        # Forward fill benchmark prices for any missing dates
        df['benchmark_close'] = df['benchmark_close'].ffill()
        
        # Relative strength ratio
        df['rs_vs_benchmark'] = df['close'] / df['benchmark_close']
        
        # RS ROC (20-day)
        if len(df) >= 20:
            df['rs_roc_20'] = df['rs_vs_benchmark'].pct_change(periods=20)
        else:
            df['rs_roc_20'] = np.nan
        
        # RS velocity and acceleration
        rs_log_return = np.log(df['rs_vs_benchmark'] / df['rs_vs_benchmark'].shift(1))
        df['rs_velocity'] = rs_log_return.ewm(span=5, adjust=False).mean()
        df['rs_acceleration'] = df['rs_velocity'].diff()
        
        # RS breakout (ratio breaks out even if price hasn't)
        if len(df) >= 20:
            rs_high_20 = df['rs_vs_benchmark'].rolling(window=20).max()
            df['rs_breakout'] = df['rs_vs_benchmark'] > rs_high_20.shift(1)
        else:
            df['rs_breakout'] = False
        
        return df
    
    # =========================================================================
    # Attention Signals
    # =========================================================================
    
    def _calculate_attention_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate attention signals and overall attention score."""
        
        # Initialize signal columns
        df['signal_squeeze_release'] = False
        df['signal_breakout_participation'] = False
        df['signal_momentum_inflection'] = False
        df['signal_trend_ignition'] = False
        df['signal_rs_breakout'] = False
        df['signal_volatility_shock'] = False
        df['signal_exhaustion'] = False
        df['signal_trend_breakdown'] = False
        
        # 1. Squeeze Release
        # Improved with regime context - compression breakouts more meaningful when trend supportive
        trend_supportive = (
            (df['trend_regime'] != TrendRegime.STRONG_DOWNTREND.value) |
            (df.get('rs_acceleration', pd.Series([0]*len(df), index=df.index)) > 0)
        )
        df['signal_squeeze_release'] = (
            df['squeeze_release'] & 
            ((df['rvol_20'] > 1.2) | df['breakout_up_20'] | df['breakout_down_20']) &
            trend_supportive
        )
        
        # 2. Breakout with Participation
        # Improved with anti-headfake filter (BB width expanding, not contracting)
        bb_expanding = df['bb_width_pctile'] > df['bb_width_pctile'].shift(1)  # Vol expansion
        df['signal_breakout_participation'] = (
            df['breakout_up_20'] &
            (df['rvol_20'] > 1.5) &
            (df['obv_slope_20'] > 0) &
            (df['trend_regime'] != TrendRegime.DOWNTREND.value) &
            (df['trend_regime'] != TrendRegime.STRONG_DOWNTREND.value) &
            bb_expanding  # Anti-headfake: vol should be expanding
        )
        
        # 3. Momentum Inflection (Druckenmiller setup)
        # Improved with significance gating and multi-horizon confirmation
        accel_significant = (df['accel_z_20'] > 0.3) & (df['accel_z_20'].shift(1) < -0.3)  # Significant turn
        no_new_lows = df['low'].rolling(window=5).min() >= df['low'].shift(5).rolling(window=5).min()  # Not making new lows
        
        df['signal_momentum_inflection'] = (
            (df['roc_20'] < 0) &  # Still negative
            (df['droc_20'] > 0) &  # But acceleration positive
            (accel_significant | df['accel_turn_up']) &  # Significant acceleration turn
            (df['dist_52w_low'] < 0.15) &  # Within 15% of 52w low (near support)
            no_new_lows  # Not making new lows (avoids catching falling knives)
        )
        
        # 4. Trend Ignition
        df['signal_trend_ignition'] = (
            (df['roc_20'] > 0) &
            (df['droc_20'] > 0) &
            (df['squeeze_release'] | (df['bb_width_pctile'] < 20)) &
            (df['close'] > df['sma_50'])
        )
        
        # 5. RS Breakout (if benchmark available)
        if 'rs_roc_20' in df.columns:
            df['signal_rs_breakout'] = (
                (df['rs_roc_20'] > 0.05) &
                (df['rs_acceleration'] > 0) &
                (df['roc_20'] > 0)
            )
        
        # 6. Volatility Shock
        if 'return_1d' in df.columns:
            return_std = df['log_return'].rolling(window=20).std()
            return_z = df['log_return'] / return_std
            df['signal_volatility_shock'] = (
                (np.abs(return_z) > 3) &
                (df['volume_z_60'] > 2)
            )
        
        # EXIT SIGNALS
        
        # 7. Exhaustion Warning
        if len(df) >= 63:
            roc_pctile_90 = df['roc_20'].rolling(window=63).quantile(0.9)
            df['signal_exhaustion'] = (
                (df['roc_20'] > roc_pctile_90) &
                (df['droc_20'] < 0) &
                (df['rvol_20'] < df['rvol_20'].shift(1)) &
                (df['rvol_20'].shift(1) < df['rvol_20'].shift(2)) &
                (df['rvol_20'].shift(2) < df['rvol_20'].shift(3))
            )
        
        # 8. Trend Breakdown
        df['signal_trend_breakdown'] = (
            (df['close'] < df['sma_50']) &
            (df['ma_slope_50'] < 0) &
            (df['obv_slope_20'] < 0)
        )
        
        # Calculate overall attention score (0-100) with component tracking
        df['attention_score'] = 0.0
        
        # Signal weights
        signal_weights = {
            'squeeze_release': 20,
            'breakout_participation': 25,
            'momentum_inflection': 30,
            'trend_ignition': 25,
            'rs_breakout': 15,
            'volatility_shock': 15,
            'exhaustion': -20,
            'trend_breakdown': -25,
        }
        
        # Apply weights and track components
        for signal_name, weight in signal_weights.items():
            col = f'signal_{signal_name}'
            if col in df.columns:
                df.loc[df[col], 'attention_score'] += weight
        
        # Normalize to 0-100
        df['attention_score'] = df['attention_score'].clip(-100, 100)
        
        # Create attention_score_components column (as dict for each row)
        def build_components(row):
            components = {}
            for signal_name, weight in signal_weights.items():
                col = f'signal_{signal_name}'
                if col in row and row[col]:
                    components[signal_name] = weight
            return components if components else None
        
        df['attention_score_components'] = df.apply(build_components, axis=1)
        
        return df
    
    def get_latest_features(self, df: pd.DataFrame) -> Dict:
        """
        Get the latest technical features as a dictionary.
        
        Args:
            df: DataFrame with calculated features
            
        Returns:
            Dictionary with latest feature values
        """
        if df.empty:
            return {}
        
        latest = df.iloc[-1]
        
        # Handle date - it might be in the index or as a column
        if 'date' in latest.index:
            date_val = latest['date']
        elif hasattr(latest, 'name'):
            date_val = latest.name
        else:
            date_val = None
        
        result = {
            'date': date_val.isoformat() if isinstance(date_val, (datetime, date)) else str(date_val) if date_val else None,
            'close': float(latest['close']),
            
            # Returns
            'return_1d': self._safe_float(latest.get('return_1d')),
            'return_5d': self._safe_float(latest.get('return_5d')),
            'return_21d': self._safe_float(latest.get('return_21d')),
            'return_63d': self._safe_float(latest.get('return_63d')),
            
            # Trend
            'ma_dist_20': self._safe_float(latest.get('ma_dist_20')),
            'ma_dist_50': self._safe_float(latest.get('ma_dist_50')),
            'ma_dist_200': self._safe_float(latest.get('ma_dist_200')),
            'ma_slope_50': self._safe_float(latest.get('ma_slope_50')),
            'trend_regime': latest.get('trend_regime'),
            
            # Momentum
            'roc_5': self._safe_float(latest.get('roc_5')),
            'roc_20': self._safe_float(latest.get('roc_20')),
            'roc_63': self._safe_float(latest.get('roc_63')),
            'droc_20': self._safe_float(latest.get('droc_20')),
            'vel_ema_5': self._safe_float(latest.get('vel_ema_5')),
            'accel_ema_5': self._safe_float(latest.get('accel_ema_5')),
            'accel_turn_up': self._safe_bool(latest.get('accel_turn_up')),
            'rsi_14': self._safe_float(latest.get('rsi_14')),
            'macd_histogram': self._safe_float(latest.get('macd_histogram')),
            
            # Volatility
            'atr_pct': self._safe_float(latest.get('atr_pct')),
            'realized_vol_20': self._safe_float(latest.get('realized_vol_20')),
            'bb_width': self._safe_float(latest.get('bb_width')),
            'bb_width_pctile': self._safe_float(latest.get('bb_width_pctile')),
            'squeeze_flag': self._safe_bool(latest.get('squeeze_flag')),
            'squeeze_release': self._safe_bool(latest.get('squeeze_release')),
            
            # Volume
            'dollar_volume': self._safe_float(latest.get('dollar_volume')),
            'rvol_20': self._safe_float(latest.get('rvol_20')),
            'volume_z_60': self._safe_float(latest.get('volume_z_60')),
            'obv_slope_20': self._safe_float(latest.get('obv_slope_20')),
            
            # Levels
            'dist_52w_high': self._safe_float(latest.get('dist_52w_high')),
            'dist_52w_low': self._safe_float(latest.get('dist_52w_low')),
            'breakout_up_20': self._safe_bool(latest.get('breakout_up_20')),
            'breakout_down_20': self._safe_bool(latest.get('breakout_down_20')),
            
            # Relative Strength
            'rs_vs_benchmark': self._safe_float(latest.get('rs_vs_benchmark')),
            'rs_roc_20': self._safe_float(latest.get('rs_roc_20')),
            
            # Signals
            'signal_squeeze_release': self._safe_bool(latest.get('signal_squeeze_release')),
            'signal_breakout_participation': self._safe_bool(latest.get('signal_breakout_participation')),
            'signal_momentum_inflection': self._safe_bool(latest.get('signal_momentum_inflection')),
            'signal_trend_ignition': self._safe_bool(latest.get('signal_trend_ignition')),
            'signal_rs_breakout': self._safe_bool(latest.get('signal_rs_breakout')),
            'signal_exhaustion': self._safe_bool(latest.get('signal_exhaustion')),
            'signal_trend_breakdown': self._safe_bool(latest.get('signal_trend_breakdown')),
            'signal_volatility_shock': self._safe_bool(latest.get('signal_volatility_shock')),
            'attention_score': self._safe_float(latest.get('attention_score')),
            'attention_score_components': latest.get('attention_score_components'),
            
            # Acceleration features for significance gating
            'accel_z_20': self._safe_float(latest.get('accel_z_20')),
            'vel_z_20': self._safe_float(latest.get('vel_z_20')),
        }
        
        return result
    
    def get_active_signals(self, df: pd.DataFrame) -> List[AttentionSignal]:
        """
        Get list of active attention signals from the latest data.
        
        Args:
            df: DataFrame with calculated features
            
        Returns:
            List of AttentionSignal objects
        """
        if df.empty:
            return []
        
        latest = df.iloc[-1]
        signals = []
        
        signal_configs = [
            ('signal_squeeze_release', 'squeeze_release', 'bullish', 0.7, 
             'Volatility compression releasing - potential directional move starting'),
            ('signal_breakout_participation', 'breakout_participation', 'bullish', 0.8,
             'Price breaking out of range with strong volume confirmation'),
            ('signal_momentum_inflection', 'momentum_inflection', 'bullish', 0.85,
             'Momentum turning positive while price still depressed - early bottom signal'),
            ('signal_trend_ignition', 'trend_ignition', 'bullish', 0.75,
             'Positive momentum accelerating out of compression - new trend beginning'),
            ('signal_rs_breakout', 'rs_breakout', 'bullish', 0.65,
             'Gaining relative strength vs benchmark - rotation into this asset'),
            ('signal_volatility_shock', 'volatility_shock', 'neutral', 0.6,
             'Unusual price move with high volume - something fundamentally changed'),
            ('signal_exhaustion', 'exhaustion', 'bearish', 0.7,
             'Momentum at extreme high but decelerating - potential top forming'),
            ('signal_trend_breakdown', 'trend_breakdown', 'bearish', 0.75,
             'Lost key support with negative momentum - structural damage'),
        ]
        
        for col, signal_type, direction, strength, description in signal_configs:
            if latest.get(col, False):
                features = {
                    'roc_20': self._safe_float(latest.get('roc_20')),
                    'droc_20': self._safe_float(latest.get('droc_20')),
                    'rvol_20': self._safe_float(latest.get('rvol_20')),
                    'bb_width_pctile': self._safe_float(latest.get('bb_width_pctile')),
                    'trend_regime': latest.get('trend_regime'),
                }
                signals.append(AttentionSignal(
                    signal_type=signal_type,
                    direction=direction,
                    strength=strength,
                    description=description,
                    features=features
                ))
        
        return signals
    
    @staticmethod
    def _safe_float(value) -> Optional[float]:
        """Safely convert value to float."""
        if pd.isna(value):
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    
    @staticmethod
    def _safe_bool(value) -> Optional[bool]:
        """Safely convert value to bool."""
        if pd.isna(value):
            return None
        try:
            return bool(value)
        except (TypeError, ValueError):
            return None


def calculate_features_for_symbol(
    prices_df: pd.DataFrame, 
    symbol: str,
    benchmark_df: Optional[pd.DataFrame] = None
) -> Dict:
    """
    Convenience function to calculate features for a single symbol.
    
    Args:
        prices_df: DataFrame with price data for the symbol
        symbol: Stock/crypto symbol
        benchmark_df: Optional benchmark price data
        
    Returns:
        Dictionary with symbol and latest technical features
    """
    calculator = TACalculatorV2(benchmark_df=benchmark_df)
    df_with_features = calculator.calculate_all_features(prices_df)
    features = calculator.get_latest_features(df_with_features)
    features['symbol'] = symbol
    return features


class CrossSectionalRanker:
    """
    Calculate cross-sectional ranks for features across a universe of assets.
    
    This implements the "vs peers" part of the philosophy - identifying
    assets that are unusual relative to their peer group, not just vs themselves.
    """
    
    def __init__(self):
        self.rank_features = [
            'return_21d',
            'return_63d',
            'roc_20',
            'droc_20',
            'bb_width_pctile',
            'rvol_20',
            'attention_score',
            'vel_ema_5',
            'accel_ema_5',
        ]
    
    def calculate_ranks(self, features_list: List[Dict]) -> List[Dict]:
        """
        Calculate cross-sectional percentile ranks for all features.
        
        Args:
            features_list: List of feature dictionaries for each asset
            
        Returns:
            List of feature dictionaries with added rank columns
        """
        if not features_list:
            return []
        
        # Convert to DataFrame for easier ranking
        df = pd.DataFrame(features_list)
        
        # Calculate percentile ranks for each feature
        for feature in self.rank_features:
            if feature in df.columns:
                # Rank as percentile (0-100)
                df[f'cs_rank_{feature}'] = df[feature].rank(pct=True, na_option='keep') * 100
        
        # Calculate composite unusualness score
        rank_cols = [c for c in df.columns if c.startswith('cs_rank_')]
        if rank_cols:
            # Assets in extreme percentiles (>90 or <10) are more unusual
            df['cs_unusualness'] = 0.0
            for col in rank_cols:
                # Score based on distance from median (50th percentile)
                df['cs_unusualness'] += np.abs(df[col] - 50)
            df['cs_unusualness'] = df['cs_unusualness'] / len(rank_cols)
        
        # Convert back to list of dicts
        return df.to_dict('records')
    
    def calculate_sector_ranks(
        self, 
        features_list: List[Dict], 
        sector_field: str = 'sector'
    ) -> List[Dict]:
        """
        Calculate ranks within sector groups.
        
        Args:
            features_list: List of feature dictionaries
            sector_field: Field name containing sector classification
            
        Returns:
            List with added sector rank columns
        """
        if not features_list:
            return []
        
        df = pd.DataFrame(features_list)
        
        if sector_field not in df.columns:
            return features_list
        
        # Group by sector and rank within each group
        for feature in self.rank_features:
            if feature in df.columns:
                df[f'sector_rank_{feature}'] = df.groupby(sector_field)[feature].rank(
                    pct=True, na_option='keep'
                ) * 100
        
        return df.to_dict('records')


def calculate_universe_features(
    price_data: Dict[str, pd.DataFrame],
    benchmark_df: Optional[pd.DataFrame] = None,
    include_ranks: bool = True
) -> List[Dict]:
    """
    Calculate features for an entire universe of assets with cross-sectional ranks.
    
    Args:
        price_data: Dictionary mapping symbol -> price DataFrame
        benchmark_df: Optional benchmark price data
        include_ranks: Whether to calculate cross-sectional ranks
        
    Returns:
        List of feature dictionaries with optional rank columns
    """
    calculator = TACalculatorV2(benchmark_df=benchmark_df)
    all_features = []
    
    for symbol, prices_df in price_data.items():
        try:
            if prices_df.empty or len(prices_df) < 50:
                continue
            
            df_with_features = calculator.calculate_all_features(prices_df)
            features = calculator.get_latest_features(df_with_features)
            features['symbol'] = symbol
            all_features.append(features)
            
        except Exception as e:
            print(f"Error calculating features for {symbol}: {e}")
            continue
    
    if include_ranks and all_features:
        ranker = CrossSectionalRanker()
        all_features = ranker.calculate_ranks(all_features)
    
    return all_features
