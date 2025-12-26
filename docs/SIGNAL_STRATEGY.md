# Stratos Signal Engine - Signal Strategy

## Executive Summary

Based on expert feedback, this document defines the refined signal strategy for the Stratos Signal Engine, focusing on **medium to long-term setups** for both entries and exits. The key insight is to move beyond simple indicator thresholds toward detecting **"pay attention" moments** - regime shifts, volatility expansions, momentum inflections, and relative strength changes.

---

## Core Philosophy

### What "Pay Attention" Means in Trading

Professional traders pay attention when one of these 5 conditions changes:

| Condition | Description | Why It Matters |
|-----------|-------------|----------------|
| **Regime Shift** | Sideways → trend, or trend → breakdown | Signals new opportunity or risk |
| **Volatility Expansion** | Squeeze → expansion (compression release) | Most reliable attention trigger across all assets |
| **Breakout/Breakdown** | Price leaves a well-defined range | Especially with volume/volatility confirmation |
| **Momentum Inflection** | Acceleration/deceleration of momentum | Druckenmiller-style: catches turns early |
| **Relative Strength Inflection** | RS vs benchmark changes direction | Rotation often starts here before headlines |

### Key Principles

1. **Cross-sectional unusualness** - Not "is RSI < 30?" but "is this asset doing something unusual vs itself and vs peers?"
2. **Regime awareness** - Same thresholds mean different things in trending vs choppy markets
3. **Multi-horizon features** - Short/medium/long windows simultaneously (5/20/63/252 days)
4. **Normalized & comparable** - Z-scores and percentiles for cross-asset comparison

---

## Feature Families (Orthogonal, Not Correlated)

### Family A: Returns & Trend State

**Purpose:** Core trend identification and regime classification

| Feature | Windows | Description |
|---------|---------|-------------|
| `log_return_Nd` | 1, 5, 21, 63, 252 | Log returns over various horizons |
| `drawdown_Nd` | 20, 63, 252 | Drawdown from rolling peak |
| `ma_distance_N` | 20, 50, 200 | (close − SMA) / SMA |
| `ma_slope_N` | 20, 50, 200 | Rolling linear regression slope of MA |
| `trend_regime` | - | Discrete: uptrend, downtrend, sideways |

**Trend Regime Flags:**
- `close > MA200` (structural uptrend)
- `MA50 > MA200` (long trend confirmation)
- `price above rising MA` vs `price above falling MA` (huge difference)

### Family B: Momentum & Inflection (Druckenmiller-Style)

**Purpose:** Detect momentum shifts and inflection points BEFORE price confirms

#### Rate of Change (ROC)
| Feature | Windows | Description |
|---------|---------|-------------|
| `roc_N` | 5, 10, 20, 63 | (close_t / close_{t-N}) - 1 |
| `roc_z_N` | 5, 20, 63 | ROC / rolling_stdev (normalized) |

#### Velocity & Acceleration (The Druckenmiller Edge)
| Feature | Description |
|---------|-------------|
| `vel_1d` | Log return (daily velocity) |
| `vel_ema_5` | EMA(log_return, 5) - smoothed velocity |
| `vel_ema_10` | EMA(log_return, 10) |
| `accel_ema_5` | vel_ema_5(t) - vel_ema_5(t-1) |
| `accel_ema_10` | vel_ema_10(t) - vel_ema_10(t-1) |
| `droc_5` | ROC_5(t) - ROC_5(t-1) - acceleration of 5-day ROC |
| `droc_20` | ROC_20(t) - ROC_20(t-1) - acceleration of 20-day ROC |
| `droc_63` | ROC_63(t) - ROC_63(t-1) - acceleration of 63-day ROC |
| `vel_z_20` | Velocity z-score over 20 days |
| `accel_z_20` | Acceleration z-score over 20 days |
| `accel_turn_flag` | Boolean: acceleration crosses from <0 to >0 |

#### Traditional Momentum (Keep but Don't Over-rely)
| Feature | Description |
|---------|-------------|
| `rsi_14` | Relative Strength Index (14-day) |
| `macd_line` | 12-26 EMA difference |
| `macd_signal` | 9-day EMA of MACD |
| `macd_histogram` | MACD - Signal (momentum acceleration proxy) |
| `macd_hist_slope` | Change in histogram (inflection detection) |

### Family C: Volatility & Regime (Attention Engine Gold)

**Purpose:** Identify compression → expansion setups and volatility regime shifts

| Feature | Description |
|---------|-------------|
| `atr_14` | Average True Range (14-day) |
| `atr_pct` | ATR / close (normalized ATR) |
| `realized_vol_N` | Stdev of returns over 10, 20, 60 days |
| `vol_of_vol` | Stdev of realized_vol (volatility regime stability) |
| `bb_width` | (Upper - Lower) / Middle Bollinger Band |
| `bb_width_pctile_252` | Percentile rank of BB width over 252 days |
| `atr_pctile_252` | Percentile rank of ATR over 252 days |
| `squeeze_flag` | Boolean: BB inside Keltner OR BB width < 10th percentile |
| `squeeze_release` | Boolean: squeeze_flag was True yesterday, False today |

**Key Insight:** `bb_width_pctile_252` and `atr_pctile_252` are **killer attention filters**. Bottom 10% = coiled spring ready to move.

### Family D: Volume & Participation

**Purpose:** Confirm moves have real conviction, filter out noise

| Feature | Description |
|---------|-------------|
| `dollar_volume` | close × volume (comparable across assets) |
| `dollar_volume_sma_20` | 20-day average dollar volume |
| `rvol_20` | Relative volume: volume / SMA(volume, 20) |
| `volume_z_60` | (volume - mean) / stdev over 60 days |
| `obv` | On-Balance Volume |
| `obv_slope_20` | Slope of OBV over 20 days |
| `obv_divergence` | Price making new high but OBV not (bearish) |
| `illiquidity` | |return| / dollar_volume (Amihud ratio) |

**Best Practice:** Include liquidity filters (minimum dollar volume) to avoid untradeable names.

### Family E: Levels & Breakouts

**Purpose:** Detect range exits with confirmation

| Feature | Description |
|---------|-------------|
| `donchian_high_20` | 20-day rolling high |
| `donchian_low_20` | 20-day rolling low |
| `donchian_high_55` | 55-day rolling high |
| `dist_52w_high` | (close - 52w_high) / 52w_high |
| `dist_52w_low` | (close - 52w_low) / 52w_low |
| `breakout_up_20` | close > donchian_high_20[yesterday] |
| `breakout_down_20` | close < donchian_low_20[yesterday] |
| `breakout_confirmed` | breakout + (rvol_20 > 1.5 OR squeeze_release) |

### Family F: Relative Strength

**Purpose:** Detect rotation before headlines catch up

| Feature | Description |
|---------|-------------|
| `rs_vs_benchmark` | close_asset / close_benchmark (SPY for equities, BTC for crypto) |
| `rs_roc_20` | 20-day ROC of relative strength ratio |
| `rs_velocity` | Velocity of RS ratio |
| `rs_acceleration` | Acceleration of RS ratio |
| `rs_breakout` | RS ratio breaks out even if price hasn't |

---

## Attention Triggers (Entry Signals)

These are **"pay attention" flags**, not automatic trade entries. They identify assets worth deeper analysis.

### 1. Compression → Expansion (Squeeze Release)
```
squeeze_flag[yesterday] = True
AND squeeze_flag[today] = False
AND (rvol_20 > 1.2 OR breakout_up_20 OR breakout_down_20)
```
**Interpretation:** Volatility coil releasing with participation. High-probability directional move starting.

### 2. Breakout with Participation
```
breakout_up_20 = True
AND rvol_20 > 1.5
AND obv_slope_20 > 0
AND trend_regime != 'downtrend'
```
**Interpretation:** Price leaving range with volume confirmation. Not a head-fake.

### 3. Momentum Inflection (Druckenmiller Setup)
```
roc_20 < 0 (still negative)
AND droc_20 > 0 (but acceleration positive - slowing descent)
AND accel_turn_flag = True
AND price near support (dist_52w_low > -0.15)
```
**Interpretation:** Downtrend losing steam. Momentum turning before price confirms. Early bottom signal.

### 4. Trend Ignition
```
roc_20 > 0
AND droc_20 > 0 (momentum accelerating)
AND squeeze_release = True OR bb_width_pctile_252 < 20
AND close > ma_50
```
**Interpretation:** Positive momentum accelerating out of compression. Trend beginning.

### 5. RS Breakout (Rotation Signal)
```
rs_roc_20 > 0.05 (RS improving vs benchmark)
AND rs_acceleration > 0
AND roc_20 > 0
```
**Interpretation:** Asset gaining relative strength. Rotation into this name starting.

### 6. Volatility Shock
```
|return_1d_z| > 3 (extreme move)
AND volume_z_60 > 2 (on high volume)
AND NOT earnings_proximity (if available)
```
**Interpretation:** Unusual move with conviction. Something changed fundamentally.

---

## Exit Signals (When to Pay Attention to Exits)

### 1. Exhaustion Warning
```
roc_20 > roc_20_pctile_90 (momentum at extreme high)
AND droc_20 < 0 (but decelerating)
AND rvol_20 declining for 3+ days
```
**Interpretation:** Momentum peaked and rolling over. Trend may be exhausting.

### 2. Trend Breakdown
```
close < ma_50 (lost medium-term support)
AND ma_slope_50 turning negative
AND obv_slope_20 < 0
```
**Interpretation:** Structural trend damage. Consider reducing/exiting.

### 3. RS Deterioration
```
rs_roc_20 < -0.05 (losing vs benchmark)
AND rs_acceleration < 0
AND better alternatives exist in universe
```
**Interpretation:** Rotation OUT of this name. Capital better deployed elsewhere.

### 4. Volatility Regime Shift (Risk-Off)
```
atr_pct increasing rapidly (>50% increase in 10 days)
AND trend_regime shifting to uncertain
```
**Interpretation:** Risk environment changing. Tighten stops or reduce exposure.

---

## Asset-Class Specific Adjustments

### Equities
- Add: `gap_pct` = (open - prev_close) / prev_close
- Add: `sector_rs` = stock RS vs sector ETF
- Benchmark: SPY
- Note: Ensure split/dividend adjusted data

### Crypto
- Add: `rs_btc` = close / BTC_close
- Add: `rs_eth` = close / ETH_close (for alts)
- Benchmark: BTC
- Note: RSI thresholds may need adjustment (80/20 vs 70/30)
- Future: funding rate, OI, liquidations

### Commodities
- Benchmark: Relevant commodity index
- Future: term structure, roll yield, COT positioning
- Note: Use continuous futures with roll adjustment

---

## Implementation Priority (M1 - Ship Fast)

### Core Features (Must Have)
1. Returns: 1, 5, 21, 63 days
2. Realized vol: 20-day + vol_z_60
3. ATR%: 14-day
4. MA distances: 20, 50, 200
5. Donchian breakout: 20-day
6. BB width + BB width percentile (252)
7. RVOL 20 + volume_z_60
8. RS vs benchmark + RS ROC 20
9. Velocity/Acceleration suite:
   - vel_ema_5, accel_ema_5
   - roc_20, droc_20
   - accel_turn_flag

### Core Attention Triggers (6-10)
1. Compression → Expansion
2. Breakout with Participation
3. Momentum Inflection
4. RS Breakout
5. Volatility Shock
6. Exhaustion Warning (exit)

---

## Database Schema Recommendation

### `daily_technicals` Table (Wide Format)
```sql
CREATE TABLE daily_technicals (
    id BIGSERIAL PRIMARY KEY,
    symbol VARCHAR(20) NOT NULL,
    date DATE NOT NULL,
    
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
    
    -- Attention Scores
    attention_score DECIMAL(10,4),
    
    created_at TIMESTAMP DEFAULT NOW(),
    
    UNIQUE(symbol, date)
);

CREATE INDEX idx_technicals_date ON daily_technicals(date);
CREATE INDEX idx_technicals_symbol ON daily_technicals(symbol);
CREATE INDEX idx_technicals_attention ON daily_technicals(date, attention_score DESC);
```

### `daily_signals` Table
```sql
CREATE TABLE daily_signals (
    id BIGSERIAL PRIMARY KEY,
    symbol VARCHAR(20) NOT NULL,
    date DATE NOT NULL,
    signal_type VARCHAR(50) NOT NULL,  -- 'squeeze_release', 'momentum_inflection', etc.
    direction VARCHAR(10),  -- 'bullish', 'bearish', 'neutral'
    strength DECIMAL(10,4),  -- 0-1 confidence score
    features JSONB,  -- supporting feature values
    ai_analysis TEXT,  -- Gemini 3 Pro analysis
    created_at TIMESTAMP DEFAULT NOW(),
    
    UNIQUE(symbol, date, signal_type)
);
```

---

## Next Steps

1. **Implement TA Calculator** - Compute all features in Family A-F
2. **Build Attention Scorer** - Deterministic scoring before AI
3. **AI Filtering Layer** - Gemini 3 Pro for top N analysis
4. **Dashboard Integration** - Display signals with explanations
5. **Backtesting** - Validate signal efficacy historically
