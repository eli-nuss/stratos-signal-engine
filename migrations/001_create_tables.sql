-- Stratos Signal Engine Database Schema
-- Run this SQL in your Supabase SQL Editor

-- ============================================================================
-- Daily Technicals Table
-- Stores calculated technical indicators for each symbol/date
-- ============================================================================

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
    
    -- Momentum (Druckenmiller-style)
    roc_5 DECIMAL(10,6),
    roc_20 DECIMAL(10,6),
    roc_63 DECIMAL(10,6),
    droc_20 DECIMAL(10,6),           -- Acceleration of momentum
    vel_ema_5 DECIMAL(10,6),         -- Velocity
    accel_ema_5 DECIMAL(10,6),       -- Acceleration
    accel_turn_flag BOOLEAN,         -- Acceleration turning positive
    rsi_14 DECIMAL(10,4),
    macd_histogram DECIMAL(10,6),
    
    -- Volatility
    atr_pct DECIMAL(10,6),
    realized_vol_20 DECIMAL(10,6),
    bb_width DECIMAL(10,6),
    bb_width_pctile DECIMAL(10,4),   -- Key attention filter
    squeeze_flag BOOLEAN,            -- Volatility compression
    
    -- Volume
    dollar_volume DECIMAL(20,2),
    rvol_20 DECIMAL(10,4),           -- Relative volume
    volume_z_60 DECIMAL(10,4),
    obv_slope_20 DECIMAL(10,6),      -- Accumulation/distribution
    
    -- Levels
    dist_52w_high DECIMAL(10,6),
    dist_52w_low DECIMAL(10,6),
    breakout_up_20 BOOLEAN,
    breakout_down_20 BOOLEAN,
    
    -- Relative Strength
    rs_vs_benchmark DECIMAL(10,6),
    rs_roc_20 DECIMAL(10,6),
    
    -- Attention Score (composite)
    attention_score DECIMAL(10,4),
    
    -- Metadata
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW(),
    
    UNIQUE(symbol, date)
);

-- Indexes for common queries
CREATE INDEX IF NOT EXISTS idx_technicals_date ON daily_technicals(date);
CREATE INDEX IF NOT EXISTS idx_technicals_symbol ON daily_technicals(symbol);
CREATE INDEX IF NOT EXISTS idx_technicals_attention ON daily_technicals(date, attention_score DESC);
CREATE INDEX IF NOT EXISTS idx_technicals_regime ON daily_technicals(date, trend_regime);

-- ============================================================================
-- Daily Signals Table
-- Stores detected attention signals with AI analysis
-- ============================================================================

CREATE TABLE IF NOT EXISTS daily_signals (
    id BIGSERIAL PRIMARY KEY,
    symbol VARCHAR(20) NOT NULL,
    date DATE NOT NULL,
    signal_type VARCHAR(50) NOT NULL,  -- e.g., 'momentum_inflection', 'squeeze_release'
    direction VARCHAR(10),              -- 'bullish', 'bearish', 'neutral'
    strength DECIMAL(10,4),             -- Conviction 0-1
    features JSONB,                     -- Key features at signal time
    ai_analysis TEXT,                   -- AI-generated thesis
    
    created_at TIMESTAMP DEFAULT NOW(),
    
    UNIQUE(symbol, date, signal_type)
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_signals_date ON daily_signals(date);
CREATE INDEX IF NOT EXISTS idx_signals_symbol ON daily_signals(symbol);
CREATE INDEX IF NOT EXISTS idx_signals_type ON daily_signals(signal_type);
CREATE INDEX IF NOT EXISTS idx_signals_direction ON daily_signals(date, direction);

-- ============================================================================
-- Trigger for updated_at
-- ============================================================================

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

-- ============================================================================
-- Enable Row Level Security (optional, for production)
-- ============================================================================

-- ALTER TABLE daily_technicals ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE daily_signals ENABLE ROW LEVEL SECURITY;

-- ============================================================================
-- Sample Queries
-- ============================================================================

-- Get top attention scores for today
-- SELECT symbol, attention_score, trend_regime, droc_20, squeeze_flag
-- FROM daily_technicals
-- WHERE date = CURRENT_DATE
-- ORDER BY attention_score DESC
-- LIMIT 20;

-- Get all bullish signals for today
-- SELECT symbol, signal_type, strength, ai_analysis
-- FROM daily_signals
-- WHERE date = CURRENT_DATE AND direction = 'bullish'
-- ORDER BY strength DESC;

-- Get momentum inflection signals (the Druckenmiller setup)
-- SELECT symbol, strength, features, ai_analysis
-- FROM daily_signals
-- WHERE signal_type = 'momentum_inflection'
-- AND date >= CURRENT_DATE - INTERVAL '7 days'
-- ORDER BY date DESC, strength DESC;
