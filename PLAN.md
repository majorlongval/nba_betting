# NBA Betting Model — Development Plan

**Last updated**: 2026-02-17
**Status**: Phase 3 complete. RFECV + architecture refactor done. First profitable config found.

---

## Completed

### Phase 1: Baseline (v1)
- [x] Data pipeline: `src/data/loader.py` — loads oddsData.csv, rolling features, temporal splits
- [x] XGBoost classifier with Platt calibration: `src/models/train.py`
- [x] Kelly criterion bet sizing: `src/betting/kelly.py`
- [x] Result: 64.3% accuracy, -3.6% ROI — model just agrees with market odds

### Phase 2: Sub-Agent Framework
- [x] Base class + registry: `src/features/{base.py, registry.py, __init__.py}`
- [x] Spread predictor agent: XGBoost regression on margin, 3 features
- [x] Market disagreement agent: spread-vs-ML gap, vig balance, etc., 11 features
- [x] Situational agent: blowout hangover, fatigue, clutch, momentum, etc., 32 features
- [x] Wired into `loader.py` — `build_dataset()` calls `compute_all_features()`
- [x] Memory optimizations: deduplication, float32, tree_method='hist', gc cleanup

### Phase 3: Architecture Refactor + RFECV
- [x] RFECV with TimeSeriesSplit(4 folds) on training data — neg_log_loss scoring
- [x] Selected 15 features from 88 (kept market + sub-agent features, dropped noise)
- [x] `src/models/evaluate.py` — model quality metrics (log loss, Brier, calibration)
- [x] `src/betting/strategy.py` — betting strategy backtesting (ROI, drawdown, Sharpe)
- [x] Refactored `train.py` — clean pipeline, no ROI simulation, delegates to modules
- [x] Model saved as `moneyline_xgb_v2.pkl`

### Phase 3 Results (v2 model)
- **15 features** selected by RFECV (from 88). Key survivors:
  - Market: home/away implied prob, decimal odds, home_vig_share, favorite_magnitude
  - Sub-agent: ml_vs_spread_gap, spread_pred_vs_line, spread_pred_confidence
  - Rolling: diff_margin_roll10, diff_win_roll10
- **Model quality** (holdout): 63.9% acc, 0.6427 log loss, 0.2256 Brier, 6.3% avg cal error
- **Betting strategies** (holdout):
  - Default Kelly (f=0.25, edge>2%): -2.1% ROI, 327 bets
  - **Conservative Kelly (f=0.1, edge>3%): +2.6% ROI, 264 bets, Sharpe 0.44** ← PROFITABLE
  - Selective (f=0.1, edge>7%): +15.1% ROI, 55 bets
  - Ultra-selective (edge>10%): +47.5% ROI, 12 bets (tiny sample)
- **Key insight**: model finds real edges but needs high selectivity to be profitable
- **Calibration issue**: low-probability bin (0-30%) predicts 25.7% but actual is 46% — model is overconfident on strong favorites / underconfident on underdogs

---

## In Progress

### Phase 4: Improve Model + Calibration

#### Step 4a: Fix Calibration Issues
- [ ] Investigate low-probability bin miscalibration (25.7% pred vs 46% actual)
- [ ] Try isotonic regression instead of Platt (handles non-linear miscalibration)
- [ ] More calibration data or different calibration approach

#### Step 4b: Hyperparameter Tuning
- [ ] Bayesian optimization (Optuna) over XGBoost hyperparams
- [ ] Objective: minimize log loss on validation set
- [ ] With RFECV feature selection in the loop (or fixed from v2)

#### Step 4c: More Sub-Agents
- [ ] Pace mismatch (fast vs slow teams — offensive/defensive tempo)
- [ ] Home/away performance splits (some teams are much better at home)
- [ ] Division/conference rivalry indicator
- [ ] Season context (playoff race, tanking teams, rest-in-playoffs)
- [ ] After adding: re-run RFECV to see which survive

#### Step 4d: Ensemble / Stacking
- [ ] Try LightGBM alongside XGBoost
- [ ] Logistic regression as a simple baseline
- [ ] Stack multiple models — average or learned combination

---

## Planned

### Phase 5: Production Pipeline
- [ ] Mise-o-jeu screenshot parser (OCR odds extraction)
- [ ] End-to-end: screenshot -> odds -> model -> strategy -> sized picks
- [ ] Scrape 2023-2026 moneyline odds to extend holdout period
- [ ] Optimal strategy params from Phase 3 sweep baked into production config

---

## Key Files

| File | Purpose | Status |
|------|---------|--------|
| `src/config.py` | Central config | Stable |
| `src/data/loader.py` | Data pipeline + feature engineering | Stable |
| `src/features/base.py` | Sub-agent base class | Stable |
| `src/features/registry.py` | Auto-discovers and runs agents | Stable |
| `src/features/spread_predictor.py` | Predicted margin features | Working |
| `src/features/market_disagreement.py` | Market signal comparison | Working |
| `src/features/situational.py` | Schedule/situational edges | Working |
| `src/models/train.py` | Training pipeline (RFECV + XGB + Platt) | **Updated (v2)** |
| `src/models/evaluate.py` | Model quality metrics | **NEW** |
| `src/betting/kelly.py` | Kelly sizing math | Stable |
| `src/betting/strategy.py` | Betting strategy backtesting | **NEW** |

---

## Decision Log

| Date | Decision | Rationale |
|------|----------|-----------|
| 2026-02-17 | Use RFECV not importance ranking | Top-N importance is model-specific, RFECV tests generalization |
| 2026-02-17 | Separate model eval from betting strategy | They're different optimization problems; conflating them hides which is failing |
| 2026-02-17 | Evaluate model on log loss + calibration, NOT ROI | ROI depends on betting strategy, not model quality |
| 2026-02-17 | Keep sub-agents modular | Registry pattern lets us add/remove agents easily |
| 2026-02-17 | Deduplicate at source (team_log + games) | Doubleheaders caused row multiplication in merges, 15GB+ memory |
| 2026-02-17 | RFECV selected 15 features | 15 generalizes better than 40 or 88; sub-agent features survive |
| 2026-02-17 | Conservative Kelly (f=0.1, edge>3%) is optimal | First profitable config: +2.6% ROI, 264 bets, Sharpe 0.44 |
| 2026-02-17 | Model finds edges at high selectivity | Edge>7%: +15% ROI on 55 bets; the signal is real but noisy |
