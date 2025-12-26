"""
Technical Analysis Calculator Module

Calculates core technical indicators for equities:
- Trend: 50-day, 200-day moving averages (MA)
- Momentum: 14-day RSI, MACD
- Volatility: Bollinger Bands
- Volume: Volume spikes, moving average of volume
"""

import pandas as pd
import numpy as np
from ta.trend import SMAIndicator, MACD, EMAIndicator
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands
from typing import Dict, Optional
from datetime import datetime, date


class TACalculator:
    """Calculate technical indicators for a given price series."""
    
    def __init__(self):
        self.required_columns = ['date', 'open', 'high', 'low', 'close', 'volume']
    
    def calculate_all_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate all technical indicators for a DataFrame of price data.
        
        Args:
            df: DataFrame with columns: date, open, high, low, close, volume
            
        Returns:
            DataFrame with calculated indicators
        """
        # Ensure we have required columns
        df = df.copy()
        
        # Convert to numeric types
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Sort by date ascending for proper calculation
        df = df.sort_values('date').reset_index(drop=True)
        
        # Need at least 200 days for 200-day MA
        if len(df) < 200:
            return self._calculate_with_available_data(df)
        
        # Calculate all indicators
        df = self._calculate_trend_indicators(df)
        df = self._calculate_momentum_indicators(df)
        df = self._calculate_volatility_indicators(df)
        df = self._calculate_volume_indicators(df)
        df = self._calculate_derived_signals(df)
        
        return df
    
    def _calculate_with_available_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate indicators with limited data."""
        # Calculate what we can with available data
        if len(df) >= 50:
            df = self._calculate_trend_indicators(df, limited=True)
        if len(df) >= 14:
            df = self._calculate_momentum_indicators(df)
        if len(df) >= 20:
            df = self._calculate_volatility_indicators(df)
        if len(df) >= 20:
            df = self._calculate_volume_indicators(df)
        
        return df
    
    def _calculate_trend_indicators(self, df: pd.DataFrame, limited: bool = False) -> pd.DataFrame:
        """Calculate trend indicators: SMA 50, SMA 200, EMA 12, EMA 26."""
        close = df['close']
        
        # 50-day Simple Moving Average
        sma_50 = SMAIndicator(close=close, window=50)
        df['sma_50'] = sma_50.sma_indicator()
        
        # 200-day Simple Moving Average (if we have enough data)
        if not limited and len(df) >= 200:
            sma_200 = SMAIndicator(close=close, window=200)
            df['sma_200'] = sma_200.sma_indicator()
        else:
            df['sma_200'] = np.nan
        
        # Price vs MAs (percentage above/below)
        df['price_vs_sma50'] = ((close - df['sma_50']) / df['sma_50'] * 100).round(2)
        df['price_vs_sma200'] = ((close - df['sma_200']) / df['sma_200'] * 100).round(2)
        
        # Golden/Death Cross signals
        df['sma_50_above_200'] = df['sma_50'] > df['sma_200']
        
        return df
    
    def _calculate_momentum_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate momentum indicators: RSI, MACD."""
        close = df['close']
        
        # 14-day RSI
        rsi = RSIIndicator(close=close, window=14)
        df['rsi_14'] = rsi.rsi().round(2)
        
        # MACD (12, 26, 9)
        macd = MACD(close=close, window_slow=26, window_fast=12, window_sign=9)
        df['macd'] = macd.macd().round(4)
        df['macd_signal'] = macd.macd_signal().round(4)
        df['macd_histogram'] = macd.macd_diff().round(4)
        
        # MACD crossover signals
        df['macd_bullish_cross'] = (df['macd'] > df['macd_signal']) & (df['macd'].shift(1) <= df['macd_signal'].shift(1))
        df['macd_bearish_cross'] = (df['macd'] < df['macd_signal']) & (df['macd'].shift(1) >= df['macd_signal'].shift(1))
        
        return df
    
    def _calculate_volatility_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate volatility indicators: Bollinger Bands."""
        close = df['close']
        
        # Bollinger Bands (20, 2)
        bb = BollingerBands(close=close, window=20, window_dev=2)
        df['bb_upper'] = bb.bollinger_hband().round(4)
        df['bb_middle'] = bb.bollinger_mavg().round(4)
        df['bb_lower'] = bb.bollinger_lband().round(4)
        df['bb_width'] = bb.bollinger_wband().round(4)
        df['bb_percent'] = bb.bollinger_pband().round(4)  # %B indicator
        
        # Price position relative to bands
        df['price_at_upper_bb'] = close >= df['bb_upper']
        df['price_at_lower_bb'] = close <= df['bb_lower']
        
        return df
    
    def _calculate_volume_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate volume indicators: Volume MA, Volume spikes."""
        volume = df['volume']
        
        # 20-day Volume Moving Average
        df['volume_sma_20'] = volume.rolling(window=20).mean().round(0)
        
        # Volume ratio (current vs 20-day average)
        df['volume_ratio'] = (volume / df['volume_sma_20']).round(2)
        
        # Volume spike detection (> 2x average)
        df['volume_spike'] = df['volume_ratio'] > 2.0
        
        # High volume with price increase (bullish volume)
        df['bullish_volume'] = (df['volume_ratio'] > 1.5) & (df['close'] > df['open'])
        
        # High volume with price decrease (bearish volume)
        df['bearish_volume'] = (df['volume_ratio'] > 1.5) & (df['close'] < df['open'])
        
        return df
    
    def _calculate_derived_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate derived trading signals from indicators."""
        
        # Oversold condition (RSI < 30)
        df['is_oversold'] = df['rsi_14'] < 30
        
        # Overbought condition (RSI > 70)
        df['is_overbought'] = df['rsi_14'] > 70
        
        # Potential reversal: Oversold + at lower BB
        df['potential_bullish_reversal'] = df['is_oversold'] & df['price_at_lower_bb']
        
        # Potential reversal: Overbought + at upper BB
        df['potential_bearish_reversal'] = df['is_overbought'] & df['price_at_upper_bb']
        
        # Trend strength: Price above both MAs
        df['strong_uptrend'] = (df['close'] > df['sma_50']) & (df['close'] > df['sma_200']) & df['sma_50_above_200']
        
        # Trend weakness: Price below both MAs
        df['strong_downtrend'] = (df['close'] < df['sma_50']) & (df['close'] < df['sma_200']) & ~df['sma_50_above_200']
        
        # Breakout candidate: Price near upper BB with volume
        df['breakout_candidate'] = (df['bb_percent'] > 0.8) & (df['volume_ratio'] > 1.5)
        
        return df
    
    def get_latest_technicals(self, df: pd.DataFrame) -> Dict:
        """
        Get the latest technical indicators as a dictionary.
        
        Args:
            df: DataFrame with calculated indicators
            
        Returns:
            Dictionary with latest indicator values
        """
        if df.empty:
            return {}
        
        # Get the latest row
        latest = df.iloc[-1]
        
        # Build result dictionary
        result = {
            'date': latest['date'].isoformat() if isinstance(latest['date'], (datetime, date)) else str(latest['date']),
            'close': float(latest['close']),
            'volume': int(latest['volume']) if pd.notna(latest['volume']) else None,
            
            # Trend indicators
            'sma_50': float(latest['sma_50']) if pd.notna(latest.get('sma_50')) else None,
            'sma_200': float(latest['sma_200']) if pd.notna(latest.get('sma_200')) else None,
            'price_vs_sma50': float(latest['price_vs_sma50']) if pd.notna(latest.get('price_vs_sma50')) else None,
            'price_vs_sma200': float(latest['price_vs_sma200']) if pd.notna(latest.get('price_vs_sma200')) else None,
            'sma_50_above_200': bool(latest['sma_50_above_200']) if pd.notna(latest.get('sma_50_above_200')) else None,
            
            # Momentum indicators
            'rsi_14': float(latest['rsi_14']) if pd.notna(latest.get('rsi_14')) else None,
            'macd': float(latest['macd']) if pd.notna(latest.get('macd')) else None,
            'macd_signal': float(latest['macd_signal']) if pd.notna(latest.get('macd_signal')) else None,
            'macd_histogram': float(latest['macd_histogram']) if pd.notna(latest.get('macd_histogram')) else None,
            'macd_bullish_cross': bool(latest['macd_bullish_cross']) if pd.notna(latest.get('macd_bullish_cross')) else None,
            'macd_bearish_cross': bool(latest['macd_bearish_cross']) if pd.notna(latest.get('macd_bearish_cross')) else None,
            
            # Volatility indicators
            'bb_upper': float(latest['bb_upper']) if pd.notna(latest.get('bb_upper')) else None,
            'bb_middle': float(latest['bb_middle']) if pd.notna(latest.get('bb_middle')) else None,
            'bb_lower': float(latest['bb_lower']) if pd.notna(latest.get('bb_lower')) else None,
            'bb_width': float(latest['bb_width']) if pd.notna(latest.get('bb_width')) else None,
            'bb_percent': float(latest['bb_percent']) if pd.notna(latest.get('bb_percent')) else None,
            
            # Volume indicators
            'volume_sma_20': float(latest['volume_sma_20']) if pd.notna(latest.get('volume_sma_20')) else None,
            'volume_ratio': float(latest['volume_ratio']) if pd.notna(latest.get('volume_ratio')) else None,
            'volume_spike': bool(latest['volume_spike']) if pd.notna(latest.get('volume_spike')) else None,
            
            # Derived signals
            'is_oversold': bool(latest['is_oversold']) if pd.notna(latest.get('is_oversold')) else None,
            'is_overbought': bool(latest['is_overbought']) if pd.notna(latest.get('is_overbought')) else None,
            'potential_bullish_reversal': bool(latest['potential_bullish_reversal']) if pd.notna(latest.get('potential_bullish_reversal')) else None,
            'potential_bearish_reversal': bool(latest['potential_bearish_reversal']) if pd.notna(latest.get('potential_bearish_reversal')) else None,
            'strong_uptrend': bool(latest['strong_uptrend']) if pd.notna(latest.get('strong_uptrend')) else None,
            'strong_downtrend': bool(latest['strong_downtrend']) if pd.notna(latest.get('strong_downtrend')) else None,
            'breakout_candidate': bool(latest['breakout_candidate']) if pd.notna(latest.get('breakout_candidate')) else None,
        }
        
        return result


def calculate_technicals_for_symbol(prices_df: pd.DataFrame, symbol: str) -> Dict:
    """
    Convenience function to calculate technicals for a single symbol.
    
    Args:
        prices_df: DataFrame with price data for the symbol
        symbol: Stock symbol
        
    Returns:
        Dictionary with symbol and latest technical indicators
    """
    calculator = TACalculator()
    df_with_indicators = calculator.calculate_all_indicators(prices_df)
    technicals = calculator.get_latest_technicals(df_with_indicators)
    technicals['symbol'] = symbol
    return technicals
