# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**JARVIS NBA War Room**: A specialized ensemble betting model system that combines 10 independent agents (Rest Specialist, Efficiency Engine, Glass Dominator, etc.) feeding into a Master Brain neural network to generate high-conviction basketball betting recommendations.

**Champion Model**: Deep Memory V3 (Feb 2026) - Ensemble of MLP Neural Network + XGBoost Witness + Platt Scaling. Achieves **75.56% accuracy** on high-conviction consensus picks over unseen holdout data.

**Tech Stack**: Python 3.12, pandas, scikit-learn, xgboost, nba_api, numpy, matplotlib, beautifulsoup4

## Architecture at a Glance

The system has three layers:

1. **Specialized Agents** (`agents/` + feature engineering): 10 independent agents analyze different dimensions (rest, rebounding, efficiency, turnover risk, clutch performance, injuries, blowout psychology, referee tendencies, bench depth, pace volatility)

2. **Master Brain** (`training/` models): Deep neural network (MLP) learns non-linear interactions between agent signals. Currently using an ensemble approach (NN + XGBoost witness model) for robustness.

3. **Betting Engine** (`prediction/`, `core/`): War Room scripts apply the brain's output with Kelly Criterion staking (25% fractional Kelly, 10% daily risk cap).

**Key Processing Flow**:
- Feature engineering scripts (in `features/`) compute agent inputs from raw NBA stats
- Training scripts build the master brain from historical data with strict train/holdout separation
- Prediction scripts scan today's slate, run features, apply the brain, and generate recommendations with bet sizes

## Repository Structure (Essential Files)

```
nba_betting/
├── core/              # Kelly staking math, orchestrator, bet logger, guardrails
├── features/          # B2B, bench depth, star power, pace, injury features
├── training/          # Deep Memory builder, signal NN, meta-orchestrator, MOV engine
├── prediction/        # Daily war_room_master.py, hybrid_engine.py, slate scanners
├── data_pipeline/     # Fetch NBA stats, injury data, merge with odds
├── agents/            # Specialized agents (bench, blowout, pace, lookahead)
├── services/          # NBA/MLB API wrappers
├── experiments/       # Experiment logs with isolated work (EXP_NAME/ folders)
├── archive/           # ~100+ retired scripts (reference only)
├── audit_logs/        # Holdout validation & backtesting scripts
├── THE_VAULT_LOCKED/  # 2023-2024 audit season (READ-ONLY, production testing)
├── data/, models/, plots/, logs/  # Generated/runtime artifacts (gitignored)
└── ARCHITECTURE.md, MODELS.md, LEAKAGE_PREVENTION.md  # Key docs
```

## Common Commands

**Setup**:
```bash
python -m pip install -r requirements.txt
```

**Run a prediction (War Room scan for today's slate)**:
```bash
python prediction/war_room_master.py
```

**Build new model features** (e.g., bench depth lookup):
```bash
python features/build_bench_lookup.py
```

**Train a new Deep Memory model** (historical data → master brain):
```bash
python training/build_deep_memory.py
```

**Run an experiment** (isolated R&D):
```bash
python experiments/run_experiment.py path/to/your_experiment.py
```

**Validate a model on holdout data** (THE_VAULT_LOCKED):
```bash
python audit_logs/validate_brain.py
```

## Critical Constraints: Data Leakage Prevention

**THE IRON CURTAIN PROTOCOL** (see `LEAKAGE_PREVENTION.md`):

1. **Chronological Integrity**: Time-series features (rolling averages, streaks) MUST use `.shift(1)` to ensure the model never sees the current game's stats before predicting.

2. **Physical Separation**:
   - Training scripts use data **only up to Sept 30, 2023**
   - `THE_VAULT_LOCKED/` contains **2023-2024 audit season** (READ-ONLY for validation)
   - No training script is allowed to write to or fit() on THE_VAULT_LOCKED data

3. **Experiment Isolation**: Every work session → new `experiments/EXP_NAME/` folder with `REPORT.md` documenting train date range and validation date range explicitly

4. **Production Readiness**: A model is "Production Ready" only if it passes blind audit on THE_VAULT_LOCKED with positive ROI under realistic betting rules ($1 floor, 10% risk cap)

## Workflow Notes

- **Feature Engineering**: Use scripts in `features/` to compute agent inputs (B2B flags, bench lookups, star gaps, pace). These are merged with raw stats in `data_pipeline/`.

- **Training**: `training/build_deep_memory.py` builds the dual-sided dataset (one row per team-side) and trains the MLP. Always validate on THE_VAULT_LOCKED afterward.

- **Model Storage**: Trained models saved as `.pkl` in `models/` (gitignored). Reference via `MODELS.md` registry.

- **Daily Predictions**: `prediction/war_room_master.py` loads the champion model, fetches today's slate via nba_api, computes features, runs the brain, and outputs picks with Kelly bet sizes.

- **Odds Integration**: `data_pipeline/merge_odds.py` blends computed probabilities with actual betting odds. The hybrid engine (`prediction/hybrid_engine.py`) compares brain output to market odds to find edges.

## Key Files to Know

- `ARCHITECTURE.md` - System design (10 agents → Master Brain → betting engine)
- `MODELS.md` - Model registry (champion Deep Memory V3 vs experimental versions)
- `LEAKAGE_PREVENTION.md` - Data separation rules (critical for integrity)
- `prediction/war_room_master.py` - Main production script (loads model, scans slate, Kelly staking)
- `training/build_deep_memory.py` - Champion model training pipeline
- `experiments/LOG.md` - Experiment history and results

## Testing & Validation

- **Holdout Validation**: Run `audit_logs/validate_brain.py` on THE_VAULT_LOCKED to confirm production readiness
- **Backtesting**: Use `prediction/parlay_optimizer.py` to audit correlation assumptions in multi-game bets
- **Feature Sanity Checks**: `core/integrity_guardrail.py` validates that predictions are in reasonable ranges
- **Manual Audit**: WAR_ROOM_REPORT.md documents recent picks and actual results

## Important Notes for Future Work

1. **Don't Retrain Lightly**: The champion model (Deep Memory V3) was extensively validated on holdout data. Any retraining requires full re-validation on THE_VAULT_LOCKED with documented REPORT.md.

2. **Respect The Vault**: THE_VAULT_LOCKED is sacred. It's the model's "final exam." Never accidentally train on it.

3. **Shift and Roll**: Every rolling average or streak metric must be `.shift(1)` before feeding to the model. This is non-negotiable.

4. **Odds Sourcing**: Current odds are hardcoded in `war_room_master.py` from screenshots. If updating, use real sportsbook data and document the source.

5. **Bankroll & Kelly**: The system uses fractional Kelly (0.25) with a 10% daily risk cap. Bet sizes scale from $2.00 to $10.00 based on confidence.

6. **Agent Expansion**: New agents should be feature-engineered in `features/` and then fed into the master brain. Validate independently before adding to the ensemble.

7. **Experiment Documentation**: Every experiment should leave behind a REPORT.md explaining what was tested, why, and the results. This is how we avoid repeating failed ideas.
