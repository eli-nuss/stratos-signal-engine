# Stratos Signal Engine v2

A Druckenmiller-style "pay attention" engine for multi-asset technical analysis and signal generation.

## Overview

The Stratos Signal Engine is designed to identify **unusual** market conditions that warrant attention, not to generate automatic trade signals. It focuses on:

- **Velocity and Acceleration** of momentum (not just levels)
- **Volatility Compression → Expansion** setups
- **Relative Strength** inflections vs benchmarks
- **Cross-Sectional Unusualness** (vs peers, not just vs self)

## v2 Improvements

### Bug Fixes
- **Fixed `dist_52w_low` condition** - Changed from `> -0.15` (always true) to `< 0.15` (within 15% of 52w low)

### New Features
- **Asset Registry** - Canonical `asset_id` instead of `symbol` as primary key (handles crypto symbol collisions)
- **Signal State Machine** - States: `new` → `active` → `ended`/`invalidated` with cooldown periods
- **Cross-Sectional Ranks** - Percentile ranks vs peers for all key features
- **Acceleration Significance Gating** - Uses `accel_z_20` crossing thresholds, not raw values
- **Attention Score Components** - JSONB storage showing which signals contributed to score
- **Structured AI Output** - Full metadata: model, prompt version, tokens, latency
- **Versioned Storage** - `feature_version`, `calc_version` for reproducibility

### Improved Signal Logic
- **Squeeze Release** - Added regime context (not in strong downtrend)
- **Breakout Participation** - Added anti-headfake filter (BB width expanding)
- **Momentum Inflection** - Added "no new lows" filter to avoid falling knives

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     STRATOS SIGNAL ENGINE v2                     │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐       │
│  │   Supabase   │───▶│  TA Engine   │───▶│  AI Filter   │       │
│  │  Price Data  │    │  (102 feat)  │    │ (Gemini 3)   │       │
│  └──────────────┘    └──────────────┘    └──────────────┘       │
│         │                   │                   │                │
│         ▼                   ▼                   ▼                │
│  ┌──────────────────────────────────────────────────────┐       │
│  │                   Asset Registry                      │       │
│  │            (asset_id, asset_type, symbol)            │       │
│  └──────────────────────────────────────────────────────┘       │
│         │                   │                   │                │
│         ▼                   ▼                   ▼                │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐       │
│  │   Technicals │    │   Signals    │    │  Validation  │       │
│  │  (versioned) │    │ (state mach) │    │   (stats)    │       │
│  └──────────────┘    └──────────────┘    └──────────────┘       │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Feature Families

### Family A: Returns & Trend State
- Multi-horizon returns (1d, 5d, 21d, 63d, 252d)
- MA distances and slopes (20, 50, 200)
- Trend regime classification

### Family B: Momentum & Inflection (Druckenmiller-style)
- ROC at multiple horizons with z-scores
- **dROC** (change in ROC) - acceleration of momentum
- Velocity (EMA of log returns) and Acceleration
- `accel_z_20` for significance gating

### Family C: Volatility & Regime
- ATR, Realized Vol, Bollinger Band width
- BB width percentile (squeeze detection)
- Squeeze release detection

### Family D: Volume & Participation
- Relative Volume (RVOL)
- Volume z-score
- OBV slope (accumulation/distribution)

### Family E: Levels & Breakouts
- Distance to 52w high/low
- Donchian channel breakouts

### Family F: Relative Strength
- RS vs benchmark (SPY/BTC)
- RS ROC and acceleration

### Cross-Sectional Ranks
- `cs_rank_*` - Percentile rank vs universe
- `cs_unusualness` - Composite unusualness score

## Attention Signals

### Entry Signals (Bullish)
| Signal | Weight | Description |
|--------|--------|-------------|
| `squeeze_release` | +20 | Volatility compression releasing with volume |
| `breakout_participation` | +25 | Range breakout with volume + anti-headfake |
| `momentum_inflection` | +30 | ROC negative but dROC positive (Druckenmiller setup) |
| `trend_ignition` | +25 | Positive ROC accelerating from compression |
| `rs_breakout` | +15 | Gaining relative strength vs benchmark |
| `volatility_shock` | +15 | Extreme move with high volume |

### Exit Signals (Bearish)
| Signal | Weight | Description |
|--------|--------|-------------|
| `exhaustion` | -20 | ROC at extreme high but decelerating |
| `trend_breakdown` | -25 | Lost MA50 with negative slope and OBV |

## Signal State Machine

```
                    ┌─────────────────────┐
                    │        NEW          │
                    │  (first day alert)  │
                    └──────────┬──────────┘
                               │
                    (end of day transition)
                               │
                               ▼
                    ┌─────────────────────┐
         ┌─────────│       ACTIVE        │─────────┐
         │         │  (ongoing signal)   │         │
         │         └─────────────────────┘         │
         │                                         │
    (exit criteria met)                   (invalidation criteria)
         │                                         │
         ▼                                         ▼
┌─────────────────────┐               ┌─────────────────────┐
│       ENDED         │               │    INVALIDATED      │
│  (natural exit)     │               │  (signal failed)    │
└─────────────────────┘               └─────────────────────┘
         │                                         │
         └────────────────┬────────────────────────┘
                          │
                          ▼
                    ┌─────────────────────┐
                    │      COOLDOWN       │
                    │  (N days debounce)  │
                    └─────────────────────┘
```

## Installation

```bash
# Clone and setup
cd stratos_signal_engine
pip install -r requirements.txt

# Configure environment
cp config/.env.example config/.env
# Edit .env with your credentials
```

## Usage

### Run Daily Scan
```python
from src.signal_engine_v2 import run_daily_pipeline

results = run_daily_pipeline(asset_type='equity', verbose=True)
print(f"Generated {results['signals_generated']} signals")
```

### Command Line
```bash
python src/signal_engine_v2.py --asset-type equity --verbose
```

### API Server
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

## Database Schema

### Core Tables (v2)
- `assets` - Canonical asset registry with `asset_id`
- `daily_technicals_v2` - Features with versioning and cross-sectional ranks
- `daily_signals_v2` - Signals with state machine and JSONB AI output
- `signal_state_history` - Audit trail for state changes
- `signal_validation_stats` - Forward return tracking

### Key Improvements
- `asset_id` as foreign key (not symbol)
- `attention_score_components JSONB` - Explainable scoring
- `ai_analysis_json JSONB` - Structured AI output
- `feature_version`, `calc_version` - Reproducibility
- `state`, `triggered_at`, `cooldown_until` - State machine

## Configuration

### Environment Variables
```
SUPABASE_URL=https://xxx.supabase.co
SUPABASE_KEY=xxx
GEMINI_API_KEY=xxx
OPENAI_API_KEY=xxx (optional fallback)
```

### Model Selection
```python
# Available models
'gemini-3-pro'      # Best quality, 1M context
'gemini-3-flash'    # Fast, good quality (default)
'gemini-2.5-flash'  # Fallback
'gpt-4.1-mini'      # OpenAI fallback
```

## File Structure

```
stratos_signal_engine/
├── src/
│   ├── ta_calculator_v2.py    # Technical analysis (102 features)
│   ├── ai_filter_v2.py        # AI analysis with structured output
│   ├── signal_engine_v2.py    # Main orchestrator
│   ├── db_service_v2.py       # Database with state machine
│   ├── api.py                 # FastAPI endpoints
│   └── prompts/               # AI system prompts
├── migrations/
│   ├── 001_create_tables.sql  # Original schema
│   └── 002_improved_schema.sql # v2 schema with improvements
├── tests/
│   └── test_v2_improvements.py # Test suite
├── docs/
│   └── SIGNAL_STRATEGY.md     # Detailed signal philosophy
├── config/
│   └── .env                   # Configuration
└── README.md
```

## Testing

```bash
# Run all tests
python tests/test_v2_improvements.py

# Expected output:
# ✓ dist_52w_low fix: PASS
# ✓ Acceleration significance gating: PASS
# ✓ Cross-sectional ranks: PASS
# ✓ Attention score components: PASS
# ✓ AI filter structured output: PASS
# 5/5 tests passed
```

## The Druckenmiller Feature

The key insight that powers this engine:

```
Velocity = EMA(log_return, 5)
Acceleration = Velocity(t) - Velocity(t-1)
dROC = ROC(t) - ROC(t-1)
```

**Interpretation Matrix:**
| ROC | dROC | Meaning |
|-----|------|---------|
| + | + | Trend accelerating (strong momentum) |
| + | - | Trend decelerating (potential exhaustion) |
| - | + | **Downtrend slowing (BOTTOM SIGNAL)** |
| - | - | Downtrend accelerating (stay away) |

When `ROC < 0` (still falling) BUT `dROC > 0` (acceleration positive), the descent is slowing. This catches bottoms **before** price confirms.

## Next Steps

1. **Run SQL migration** - Execute `migrations/002_improved_schema.sql` in Supabase
2. **Set up n8n workflow** - Trigger daily scans
3. **Add crypto support** - Extend to observations table
4. **Build validation harness** - Track forward returns
5. **Add weekly timeframe** - Compute weekly features

## Version History

- **v2.0** (Dec 2025) - Major improvements based on feedback
- **v1.0** (Dec 2025) - Initial implementation
