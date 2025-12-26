# Stratos Signal Engine - Scoring System

## Overview

The Signal Engine uses a **two-stage scoring system**:

1. **Stage 1: Deterministic Attention Score** - Rule-based scoring from technical features
2. **Stage 2: AI Confidence Score** - LLM-based analysis of candidates

---

## Stage 1: Attention Score (Deterministic)

### How It Works

Each asset is evaluated against **8 signal templates**. When a signal fires, its weight is added to the `attention_score`. The score ranges from **-100 to +100**.

### Signal Weights

| Signal | Weight | Direction | What It Detects |
|--------|--------|-----------|-----------------|
| **momentum_inflection** | +30 | Bullish | Druckenmiller setup: descent slowing |
| **breakout_participation** | +25 | Bullish | Range breakout with volume confirmation |
| **trend_ignition** | +25 | Bullish | New trend starting from compression |
| **squeeze_release** | +20 | Bullish | Volatility expansion after compression |
| **rs_breakout** | +15 | Bullish | Gaining vs benchmark |
| **volatility_shock** | +15 | Neutral | Extreme move (either direction) |
| **exhaustion** | -20 | Bearish | Momentum peaked, rolling over |
| **trend_breakdown** | -25 | Bearish | Lost key support, trend damaged |

### Why These Weights?

| Weight | Reasoning |
|--------|-----------|
| **+30 (momentum_inflection)** | Highest weight because it catches bottoms *before* price confirms. Most asymmetric risk/reward. |
| **+25 (breakout_participation)** | Strong signal but requires volume confirmation. Slightly lower than inflection because it's more obvious. |
| **+25 (trend_ignition)** | New trends from compression have high follow-through, but need trend context. |
| **+20 (squeeze_release)** | Volatility expansion is meaningful but direction is uncertain without other signals. |
| **+15 (rs_breakout)** | Relative strength is a leading indicator but needs absolute price confirmation. |
| **+15 (volatility_shock)** | Extreme moves signal regime change but can go either direction. |
| **-20 (exhaustion)** | Exit warning, not as urgent as breakdown. |
| **-25 (trend_breakdown)** | Structural damage, high priority exit signal. |

---

## Signal Conditions (Exact Rules)

### Entry Signals (Bullish)

#### 1. Momentum Inflection (+30)
**The Druckenmiller Setup** - Catches bottoms before price confirms

```python
signal_momentum_inflection = (
    (roc_20 < 0) &                    # Still falling
    (droc_20 > 0) &                   # But descent slowing
    (accel_z_20 > 0.3 AND             # Significant acceleration turn
     accel_z_20_prev < -0.3) &        # (crossed from negative to positive)
    (dist_52w_low < 0.15) &           # Within 15% of 52-week low
    (no_new_5d_lows)                  # Not making new lows
)
```

**Reasoning:**
- `roc_20 < 0`: Price is still technically falling (counterintuitive entry)
- `droc_20 > 0`: But the *rate* of descent is slowing (second derivative positive)
- `accel_z_20 > 0.3`: The turn is statistically significant (not noise)
- `dist_52w_low < 0.15`: Near support zone (not catching a falling knife mid-air)
- `no_new_5d_lows`: Confirms the bottom is forming

---

#### 2. Breakout with Participation (+25)
**Confirmed Range Exit** - Breakout with institutional volume

```python
signal_breakout_participation = (
    (breakout_up_20) &                # Price above 20-day high
    (rvol_20 > 1.5) &                 # Volume 50%+ above average
    (obv_slope_20 > 0) &              # On-balance volume rising (accumulation)
    (trend_regime != DOWNTREND) &     # Not in established downtrend
    (bb_width_pctile expanding)       # Volatility expanding (not contracting)
)
```

**Reasoning:**
- `breakout_up_20`: Price cleared resistance
- `rvol_20 > 1.5`: Institutions are participating (not a head-fake)
- `obv_slope_20 > 0`: Smart money accumulating
- `trend_regime != DOWNTREND`: Don't buy breakouts into resistance
- `bb_width expanding`: Confirms it's a real expansion, not a squeeze trap

---

#### 3. Trend Ignition (+25)
**New Trend Starting** - Momentum accelerating from compression

```python
signal_trend_ignition = (
    (roc_20 > 0) &                    # Positive momentum
    (droc_20 > 0) &                   # Accelerating
    (squeeze_release OR               # Volatility expanding
     bb_width_pctile < 20) &          # OR still compressed (early)
    (close > sma_50)                  # Above trend baseline
)
```

**Reasoning:**
- `roc_20 > 0`: Trend is already positive (confirmation)
- `droc_20 > 0`: And accelerating (not exhausting)
- `squeeze_release OR bb_width < 20`: Coming out of compression (coiled spring)
- `close > sma_50`: Trend structure intact

---

#### 4. Squeeze Release (+20)
**Volatility Expansion** - Coiled spring releasing

```python
signal_squeeze_release = (
    (squeeze_release) &               # BB inside Keltner (compression ended)
    (rvol_20 > 1.2 OR                 # Volume confirming
     breakout_up_20 OR                # OR price breakout
     breakout_down_20) &              # OR price breakdown
    (trend_regime != STRONG_DOWNTREND # Not fighting major trend
     OR rs_acceleration > 0)          # OR gaining relative strength
)
```

**Reasoning:**
- `squeeze_release`: Bollinger Bands were inside Keltner Channel, now expanding
- `rvol_20 > 1.2`: Volume confirms the move is real
- `trend_regime filter`: Don't trade squeezes against strong trends unless RS improving

---

### Exit Signals (Bearish)

#### 5. Exhaustion Warning (-20)
**Momentum Peaked** - Time to take profits

```python
signal_exhaustion = (
    (roc_20 > 90th_percentile_63d) &  # Momentum at extreme
    (droc_20 < 0) &                   # Decelerating
    (rvol_20 declining 3 days)        # Volume fading
)
```

**Reasoning:**
- Momentum at historical extreme + decelerating = likely reversal
- Fading volume confirms buyers are exhausted

---

#### 6. Trend Breakdown (-25)
**Structural Damage** - Exit immediately

```python
signal_trend_breakdown = (
    (close < sma_50) &                # Lost 50-day MA
    (ma_slope_50 < 0) &               # MA turning down
    (obv_slope_20 < 0)                # Distribution (smart money selling)
)
```

**Reasoning:**
- Lost key support (50-day MA)
- MA slope negative confirms it's not a temporary dip
- OBV declining = institutions are selling

---

## Stage 2: AI Confidence Score

### How It Works

Assets with `|attention_score| >= 15` are sent to the AI (Gemini 3 Flash) for deeper analysis.

The AI assigns:
- **Attention Level**: URGENT > FOCUS > WATCH > IGNORE
- **Confidence %**: 0-100% based on setup quality

### AI Scoring Criteria

| Factor | Weight | Description |
|--------|--------|-------------|
| **Pattern Clarity** | 30% | How cleanly does the setup match the template? |
| **Multi-Signal Confluence** | 25% | Multiple signals firing together = higher confidence |
| **Regime Context** | 20% | Is the signal aligned with the broader trend? |
| **Feature Extremity** | 15% | Are the values at meaningful extremes? |
| **Historical Analog** | 10% | Does this match patterns that worked before? |

### Attention Level Mapping

| Level | Confidence Range | Action |
|-------|------------------|--------|
| **URGENT** | 85-100% | Act now, high-conviction setup |
| **FOCUS** | 70-84% | Add to watchlist, prepare entry |
| **WATCH** | 50-69% | Monitor for confirmation |
| **IGNORE** | 0-49% | Not actionable |

---

## Selection Funnel Example

Using the Top 100 scan as an example:

```
125 symbols scanned
    ↓ (attention_score >= 15)
2 bullish candidates (LMT, CMCSA)
    ↓ (attention_score <= -15)  
41 bearish candidates
    ↓ (AI analysis)
4 signals with commentary (COST, VZ, CMCSA, LMT)
```

**Why COST appeared despite not being in initial bullish list:**
- COST had `attention_score = -25` (trend_breakdown fired)
- BUT also had `momentum_inflection` features (roc < 0, droc > 0)
- AI recognized the Druckenmiller setup within the bearish context
- Elevated to URGENT because the inflection was statistically significant

---

## Thresholds Summary

| Threshold | Value | Reasoning |
|-----------|-------|-----------|
| Bullish candidate | score >= 15 | At least one entry signal fired |
| Bearish candidate | score <= -15 | At least one exit signal fired |
| Accel significance | accel_z > 0.30 | ~1 standard deviation, filters noise |
| Near 52w low | dist < 0.15 | Within 15% of support zone |
| Volume confirmation | rvol > 1.2-1.5 | 20-50% above average = institutional |
| Squeeze threshold | bb_width_pctile < 20 | Bottom 20% of historical range |
| AI URGENT threshold | confidence >= 85% | High-conviction setups only |

---

## Component Tracking

Each signal stores which components fired:

```json
{
  "symbol": "COST",
  "attention_score": -25,
  "attention_score_components": {
    "trend_breakdown": -25
  },
  "features": {
    "roc_20": -0.0251,
    "droc_20": 0.0102,
    "accel_z_20": 0.56
  }
}
```

This allows:
1. **Auditability** - Know exactly why a signal fired
2. **Debugging** - Trace false positives to specific conditions
3. **Tuning** - Adjust weights based on forward returns

---

## Technical Metrics Used Per Signal

This section details the exact technical indicators and metrics used to calculate each signal.

---

### 1. Momentum Inflection (+30) - Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| `roc_20` | `(close - close[20]) / close[20]` | 20-day Rate of Change (price momentum) |
| `droc_20` | `roc_20 - roc_20[1]` | Delta ROC (acceleration of momentum) |
| `accel_z_20` | `accel_ema_5 / return_std_20` | Z-scored acceleration (normalized) |
| `accel_ema_5` | `EMA(log_return, 5).diff()` | 5-day EMA of log returns, differenced |
| `dist_52w_low` | `(close - low_52w) / low_52w` | Distance from 52-week low (%) |
| `low_5d_min` | `min(low[-5:])` | Lowest low in last 5 days |

**Signal Logic:**
```
roc_20 < 0                    → Still falling
droc_20 > 0                   → But slowing
accel_z_20 > 0.30             → Turn is significant
accel_z_20[prev] < -0.30      → Crossed from negative
dist_52w_low < 0.15           → Near support (within 15%)
low_5d_min >= low_5d_min[5]   → Not making new lows
```

---

### 2. Breakout Participation (+25) - Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| `breakout_up_20` | `close > donchian_high_20[1]` | Price above yesterday's 20-day high |
| `donchian_high_20` | `max(high[-20:])` | 20-day Donchian Channel upper band |
| `rvol_20` | `volume / volume_sma_20` | Relative Volume (vs 20-day avg) |
| `obv_slope_20` | `linear_regression(OBV[-20:])` | On-Balance Volume trend |
| `trend_regime` | MA relationship classification | Current trend state |
| `bb_width_pctile` | `percentile_rank(bb_width, 252)` | BB width vs 1-year history |

**Signal Logic:**
```
breakout_up_20 = True         → Cleared resistance
rvol_20 > 1.5                 → Volume 50%+ above average
obv_slope_20 > 0              → Smart money accumulating
trend_regime != DOWNTREND     → Not fighting the trend
bb_width_pctile expanding     → Volatility expanding (not trap)
```

---

### 3. Trend Ignition (+25) - Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| `roc_20` | `(close - close[20]) / close[20]` | 20-day momentum |
| `droc_20` | `roc_20 - roc_20[1]` | Momentum acceleration |
| `squeeze_release` | `squeeze_flag[1] AND NOT squeeze_flag` | Volatility expanding |
| `bb_width_pctile` | `percentile_rank(bb_width, 252)` | Compression level |
| `sma_50` | `SMA(close, 50)` | 50-day Simple Moving Average |

**Signal Logic:**
```
roc_20 > 0                    → Positive momentum
droc_20 > 0                   → Accelerating
(squeeze_release OR           → Coming out of compression
 bb_width_pctile < 20)        → OR still compressed
close > sma_50                → Above trend baseline
```

---

### 4. Squeeze Release (+20) - Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| `squeeze_flag` | `squeeze_keltner OR squeeze_pctile` | Currently in squeeze |
| `squeeze_keltner` | `bb_upper < kc_upper AND bb_lower > kc_lower` | BB inside Keltner Channel |
| `squeeze_pctile` | `bb_width_pctile < 10` | BB width in bottom 10% |
| `squeeze_release` | `squeeze_flag[1] AND NOT squeeze_flag` | Squeeze just ended |
| `bb_upper/lower` | `SMA(20) ± 2*STD(20)` | Bollinger Bands |
| `kc_upper/lower` | `EMA(20) ± 1.5*ATR(10)` | Keltner Channel |
| `rvol_20` | `volume / volume_sma_20` | Relative volume |

**Signal Logic:**
```
squeeze_release = True        → Was compressed, now expanding
(rvol_20 > 1.2 OR             → Volume confirming
 breakout_up_20 OR            → OR price breakout
 breakout_down_20)            → OR price breakdown
trend_regime != STRONG_DOWN   → Not fighting major trend
 OR rs_acceleration > 0       → OR gaining relative strength
```

---

### 5. RS Breakout (+15) - Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| `rs_vs_benchmark` | `close / benchmark_close` | Relative strength ratio |
| `rs_roc_20` | `rs_vs_benchmark.pct_change(20)` | RS momentum (20-day) |
| `rs_velocity` | `EMA(log(rs_ratio), 5)` | Smoothed RS momentum |
| `rs_acceleration` | `rs_velocity.diff()` | RS momentum acceleration |
| `roc_20` | `(close - close[20]) / close[20]` | Absolute price momentum |

**Signal Logic:**
```
rs_roc_20 > 0.05              → Gaining 5%+ vs benchmark
rs_acceleration > 0           → RS momentum accelerating
roc_20 > 0                    → Absolute price also positive
```

---

### 6. Volatility Shock (+15) - Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| `log_return` | `log(close / close[1])` | Daily log return |
| `return_std_20` | `std(log_return[-20:])` | 20-day return volatility |
| `return_z` | `log_return / return_std_20` | Z-scored daily return |
| `volume_z_60` | `(volume - mean_60) / std_60` | Volume z-score (60-day) |

**Signal Logic:**
```
abs(return_z) > 3             → Move > 3 standard deviations
volume_z_60 > 2               → Volume > 2 std above average
```

---

### 7. Exhaustion (-20) - Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| `roc_20` | `(close - close[20]) / close[20]` | 20-day momentum |
| `roc_pctile_90` | `rolling_quantile(roc_20, 63, 0.9)` | 90th percentile ROC (63d) |
| `droc_20` | `roc_20 - roc_20[1]` | Momentum acceleration |
| `rvol_20` | `volume / volume_sma_20` | Relative volume |

**Signal Logic:**
```
roc_20 > roc_pctile_90        → Momentum at 90th percentile
droc_20 < 0                   → But decelerating
rvol_20 < rvol_20[1]          → Volume fading
rvol_20[1] < rvol_20[2]       → 3 consecutive days
rvol_20[2] < rvol_20[3]       → of declining volume
```

---

### 8. Trend Breakdown (-25) - Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| `sma_50` | `SMA(close, 50)` | 50-day moving average |
| `ma_slope_50` | `linear_regression(sma_50[-10:])` | MA slope (10-day) |
| `obv` | `cumsum(sign(close.diff()) * volume)` | On-Balance Volume |
| `obv_slope_20` | `linear_regression(OBV[-20:])` | OBV trend |

**Signal Logic:**
```
close < sma_50                → Lost 50-day support
ma_slope_50 < 0               → MA turning down
obv_slope_20 < 0              → Distribution (selling)
```

---

## Complete Feature List

The TA Calculator computes **102 features** across 6 families:

### Family A: Returns & Trend State (15 features)
- `return_1d`, `return_5d`, `return_21d`, `return_63d`, `return_252d`
- `drawdown_20d`, `drawdown_63d`, `drawdown_252d`
- `sma_20`, `sma_50`, `sma_200`
- `ma_dist_20`, `ma_dist_50`, `ma_dist_200`
- `ma_slope_20`, `ma_slope_50`, `ma_slope_200`
- `trend_regime`, `above_ma200`, `ma50_above_ma200`

### Family B: Momentum & Inflection (20 features)
- `roc_5`, `roc_10`, `roc_20`, `roc_63`
- `roc_z_5`, `roc_z_10`, `roc_z_20`, `roc_z_63`
- `droc_5`, `droc_10`, `droc_20`, `droc_63`
- `vel_ema_5`, `vel_ema_10`, `accel_ema_5`, `accel_ema_10`
- `vel_z_20`, `accel_z_20`
- `accel_turn_up`, `accel_turn_down`
- `rsi_14`, `macd_line`, `macd_signal`, `macd_histogram`, `macd_hist_slope`

### Family C: Volatility & Regime (15 features)
- `atr_14`, `atr_pct`, `atr_pctile`
- `realized_vol_10`, `realized_vol_20`, `realized_vol_60`
- `vol_of_vol`
- `bb_upper`, `bb_middle`, `bb_lower`, `bb_width`, `bb_pct`, `bb_width_pctile`
- `squeeze_keltner`, `squeeze_pctile`, `squeeze_flag`, `squeeze_release`

### Family D: Volume & Participation (12 features)
- `dollar_volume`, `volume_sma_20`, `dollar_volume_sma_20`
- `rvol_20`, `volume_z_60`
- `obv`, `obv_slope_20`
- `obv_bearish_div`, `obv_bullish_div`
- `illiquidity`

### Family E: Levels & Breakouts (12 features)
- `donchian_high_20`, `donchian_low_20`, `donchian_high_55`, `donchian_low_55`
- `dist_52w_high`, `dist_52w_low`
- `breakout_up_20`, `breakout_down_20`
- `breakout_confirmed_up`, `breakout_confirmed_down`
- `gap_pct`, `gap_up`, `gap_down`

### Family F: Relative Strength (6 features)
- `rs_vs_benchmark`, `rs_roc_20`
- `rs_velocity`, `rs_acceleration`
- `rs_breakout`

### Attention Signals (8 features)
- `signal_squeeze_release`, `signal_breakout_participation`
- `signal_momentum_inflection`, `signal_trend_ignition`
- `signal_rs_breakout`, `signal_volatility_shock`
- `signal_exhaustion`, `signal_trend_breakdown`
- `attention_score`, `attention_score_components`

---

## Version History

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | 2025-12-26 | Initial scoring system |
| 2.0 | 2025-12-26 | Added accel_z gating, fixed dist_52w_low bug |
