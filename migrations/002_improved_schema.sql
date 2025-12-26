-- Stratos Signal Engine - Improved Schema v2
-- Addresses feedback:
-- 1. asset_id instead of symbol as key
-- 2. Signal state machine with debouncing
-- 3. Versioning for features and AI
-- 4. JSONB for AI output and score components
-- 5. Cross-sectional rank storage

-- ============================================================================
-- ASSETS TABLE (canonical asset registry)
-- ============================================================================
CREATE TABLE IF NOT EXISTS assets (
    asset_id BIGSERIAL PRIMARY KEY,
    asset_type VARCHAR(20) NOT NULL CHECK (asset_type IN ('equity', 'crypto', 'commodity', 'fx', 'rate')),
    symbol VARCHAR(50) NOT NULL,
    name VARCHAR(255),
    
    -- Vendor IDs for different data sources
    alpha_vantage_symbol VARCHAR(50),
    coingecko_id VARCHAR(100),
    glassnode_asset VARCHAR(50),
    
    -- Metadata
    sector VARCHAR(100),
    industry VARCHAR(200),
    exchange VARCHAR(50),
    currency VARCHAR(10),
    
    -- Status
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    
    -- Unique constraint on type + symbol combo
    UNIQUE(asset_type, symbol)
);

-- Index for fast lookups
CREATE INDEX IF NOT EXISTS idx_assets_symbol ON assets(symbol);
CREATE INDEX IF NOT EXISTS idx_assets_type ON assets(asset_type);
CREATE INDEX IF NOT EXISTS idx_assets_coingecko ON assets(coingecko_id) WHERE coingecko_id IS NOT NULL;

-- ============================================================================
-- DAILY TECHNICALS (with versioning and cross-sectional ranks)
-- ============================================================================
CREATE TABLE IF NOT EXISTS daily_technicals_v2 (
    id BIGSERIAL PRIMARY KEY,
    asset_id BIGINT NOT NULL REFERENCES assets(asset_id),
    date DATE NOT NULL,
    
    -- Versioning
    feature_version VARCHAR(20) NOT NULL DEFAULT '2.0',
    calc_version VARCHAR(50),  -- git commit hash or version tag
    data_vendor VARCHAR(50),
    asof_timestamp TIMESTAMPTZ DEFAULT NOW(),
    
    -- Price
    close DECIMAL(20,6),
    
    -- Returns
    return_1d DECIMAL(10,6),
    return_5d DECIMAL(10,6),
    return_21d DECIMAL(10,6),
    return_63d DECIMAL(10,6),
    return_252d DECIMAL(10,6),
    
    -- Trend
    ma_dist_20 DECIMAL(10,6),
    ma_dist_50 DECIMAL(10,6),
    ma_dist_200 DECIMAL(10,6),
    ma_slope_20 DECIMAL(10,6),
    ma_slope_50 DECIMAL(10,6),
    ma_slope_200 DECIMAL(10,6),
    trend_regime VARCHAR(20),
    
    -- Momentum & Inflection
    roc_5 DECIMAL(10,6),
    roc_10 DECIMAL(10,6),
    roc_20 DECIMAL(10,6),
    roc_63 DECIMAL(10,6),
    roc_z_20 DECIMAL(10,6),
    droc_20 DECIMAL(10,6),
    droc_63 DECIMAL(10,6),
    vel_ema_5 DECIMAL(10,6),
    vel_ema_10 DECIMAL(10,6),
    accel_ema_5 DECIMAL(10,6),
    accel_z_20 DECIMAL(10,6),
    accel_turn_up BOOLEAN,
    accel_turn_down BOOLEAN,
    rsi_14 DECIMAL(10,4),
    macd_histogram DECIMAL(10,6),
    
    -- Volatility
    atr_pct DECIMAL(10,6),
    realized_vol_20 DECIMAL(10,6),
    bb_width DECIMAL(10,6),
    bb_width_pctile DECIMAL(10,4),
    squeeze_flag BOOLEAN,
    squeeze_release BOOLEAN,
    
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
    rs_acceleration DECIMAL(10,6),
    
    -- Cross-Sectional Ranks (0-100 percentile)
    cs_rank_return_21d DECIMAL(5,2),
    cs_rank_roc_20 DECIMAL(5,2),
    cs_rank_droc_20 DECIMAL(5,2),
    cs_rank_rvol_20 DECIMAL(5,2),
    cs_rank_bb_width_pctile DECIMAL(5,2),
    cs_rank_attention_score DECIMAL(5,2),
    cs_unusualness DECIMAL(5,2),
    
    -- Attention Score with Components
    attention_score DECIMAL(10,4),
    attention_score_components JSONB,  -- {"squeeze_release": 20, "momentum_inflection": 30, ...}
    
    -- Timestamps
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    
    -- Unique constraint
    UNIQUE(asset_id, date, feature_version)
);

-- Indexes for fast queries
CREATE INDEX IF NOT EXISTS idx_technicals_v2_date ON daily_technicals_v2(date);
CREATE INDEX IF NOT EXISTS idx_technicals_v2_asset_date ON daily_technicals_v2(asset_id, date);
CREATE INDEX IF NOT EXISTS idx_technicals_v2_attention ON daily_technicals_v2(date, attention_score DESC);

-- ============================================================================
-- DAILY SIGNALS (with state machine and debouncing)
-- ============================================================================
CREATE TABLE IF NOT EXISTS daily_signals_v2 (
    id BIGSERIAL PRIMARY KEY,
    asset_id BIGINT NOT NULL REFERENCES assets(asset_id),
    signal_type VARCHAR(50) NOT NULL,
    
    -- State Machine
    state VARCHAR(20) NOT NULL DEFAULT 'new' CHECK (state IN ('new', 'active', 'ended', 'invalidated')),
    triggered_at DATE NOT NULL,
    ended_at DATE,
    cooldown_until DATE,
    invalidation_reason VARCHAR(255),
    
    -- Signal Details
    direction VARCHAR(20) NOT NULL CHECK (direction IN ('bullish', 'bearish', 'neutral')),
    strength DECIMAL(5,4),
    attention_score_at_trigger DECIMAL(10,4),
    
    -- Features at trigger time
    features_at_trigger JSONB NOT NULL,
    
    -- AI Analysis (structured)
    ai_analysis_json JSONB,
    ai_model VARCHAR(50),
    ai_prompt_version VARCHAR(20),
    ai_tokens_in INTEGER,
    ai_tokens_out INTEGER,
    ai_latency_ms INTEGER,
    
    -- Extracted AI fields for easy querying
    ai_conviction DECIMAL(5,4),
    ai_thesis TEXT,
    ai_primary_signal VARCHAR(50),
    
    -- Versioning
    signal_version VARCHAR(20) NOT NULL DEFAULT '2.0',
    
    -- Timestamps
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    
    -- Unique: one active signal per type per asset
    UNIQUE(asset_id, signal_type, triggered_at)
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_signals_v2_state ON daily_signals_v2(state) WHERE state IN ('new', 'active');
CREATE INDEX IF NOT EXISTS idx_signals_v2_asset ON daily_signals_v2(asset_id);
CREATE INDEX IF NOT EXISTS idx_signals_v2_triggered ON daily_signals_v2(triggered_at);
CREATE INDEX IF NOT EXISTS idx_signals_v2_type ON daily_signals_v2(signal_type);

-- ============================================================================
-- SIGNAL HISTORY (for tracking state changes)
-- ============================================================================
CREATE TABLE IF NOT EXISTS signal_state_history (
    id BIGSERIAL PRIMARY KEY,
    signal_id BIGINT NOT NULL REFERENCES daily_signals_v2(id),
    old_state VARCHAR(20),
    new_state VARCHAR(20) NOT NULL,
    reason VARCHAR(255),
    changed_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_signal_history_signal ON signal_state_history(signal_id);

-- ============================================================================
-- VALIDATION STATS (for tuning thresholds)
-- ============================================================================
CREATE TABLE IF NOT EXISTS signal_validation_stats (
    id BIGSERIAL PRIMARY KEY,
    signal_id BIGINT NOT NULL REFERENCES daily_signals_v2(id),
    
    -- Forward returns
    return_5d DECIMAL(10,6),
    return_21d DECIMAL(10,6),
    return_63d DECIMAL(10,6),
    
    -- Max adverse excursion (worst drawdown after signal)
    mae_5d DECIMAL(10,6),
    mae_21d DECIMAL(10,6),
    
    -- Max favorable excursion (best gain after signal)
    mfe_5d DECIMAL(10,6),
    mfe_21d DECIMAL(10,6),
    
    -- Days until invalidation (if applicable)
    days_to_invalidation INTEGER,
    
    -- Calculated at
    calculated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_validation_signal ON signal_validation_stats(signal_id);

-- ============================================================================
-- HELPER FUNCTIONS
-- ============================================================================

-- Function to get or create asset_id
CREATE OR REPLACE FUNCTION get_or_create_asset(
    p_asset_type VARCHAR(20),
    p_symbol VARCHAR(50),
    p_name VARCHAR(255) DEFAULT NULL
) RETURNS BIGINT AS $$
DECLARE
    v_asset_id BIGINT;
BEGIN
    -- Try to find existing
    SELECT asset_id INTO v_asset_id
    FROM assets
    WHERE asset_type = p_asset_type AND symbol = p_symbol;
    
    -- Create if not exists
    IF v_asset_id IS NULL THEN
        INSERT INTO assets (asset_type, symbol, name)
        VALUES (p_asset_type, p_symbol, p_name)
        RETURNING asset_id INTO v_asset_id;
    END IF;
    
    RETURN v_asset_id;
END;
$$ LANGUAGE plpgsql;

-- Function to update signal state
CREATE OR REPLACE FUNCTION update_signal_state(
    p_signal_id BIGINT,
    p_new_state VARCHAR(20),
    p_reason VARCHAR(255) DEFAULT NULL
) RETURNS VOID AS $$
DECLARE
    v_old_state VARCHAR(20);
BEGIN
    -- Get current state
    SELECT state INTO v_old_state FROM daily_signals_v2 WHERE id = p_signal_id;
    
    -- Update signal
    UPDATE daily_signals_v2
    SET state = p_new_state,
        invalidation_reason = COALESCE(p_reason, invalidation_reason),
        ended_at = CASE WHEN p_new_state IN ('ended', 'invalidated') THEN CURRENT_DATE ELSE ended_at END,
        updated_at = NOW()
    WHERE id = p_signal_id;
    
    -- Record history
    INSERT INTO signal_state_history (signal_id, old_state, new_state, reason)
    VALUES (p_signal_id, v_old_state, p_new_state, p_reason);
END;
$$ LANGUAGE plpgsql;

-- ============================================================================
-- VIEWS
-- ============================================================================

-- Active signals view
CREATE OR REPLACE VIEW active_signals AS
SELECT 
    s.id,
    a.asset_type,
    a.symbol,
    a.name,
    s.signal_type,
    s.direction,
    s.strength,
    s.triggered_at,
    s.attention_score_at_trigger,
    s.ai_conviction,
    s.ai_thesis,
    s.features_at_trigger
FROM daily_signals_v2 s
JOIN assets a ON s.asset_id = a.asset_id
WHERE s.state IN ('new', 'active')
ORDER BY s.triggered_at DESC, s.attention_score_at_trigger DESC;

-- Daily digest view (new signals from today)
CREATE OR REPLACE VIEW daily_digest AS
SELECT 
    a.asset_type,
    a.symbol,
    a.name,
    s.signal_type,
    s.direction,
    s.ai_conviction,
    s.ai_thesis,
    t.attention_score,
    t.trend_regime,
    t.roc_20,
    t.droc_20,
    t.rvol_20
FROM daily_signals_v2 s
JOIN assets a ON s.asset_id = a.asset_id
LEFT JOIN daily_technicals_v2 t ON s.asset_id = t.asset_id AND s.triggered_at = t.date
WHERE s.state = 'new'
  AND s.triggered_at = CURRENT_DATE
ORDER BY s.ai_conviction DESC NULLS LAST;

-- Top attention scores view
CREATE OR REPLACE VIEW top_attention AS
SELECT 
    a.asset_type,
    a.symbol,
    a.name,
    t.date,
    t.attention_score,
    t.attention_score_components,
    t.trend_regime,
    t.roc_20,
    t.droc_20,
    t.cs_rank_attention_score,
    t.cs_unusualness
FROM daily_technicals_v2 t
JOIN assets a ON t.asset_id = a.asset_id
WHERE t.date = (SELECT MAX(date) FROM daily_technicals_v2)
ORDER BY t.attention_score DESC
LIMIT 100;
