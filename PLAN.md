# NBA Betting Model — Development Plan

**Last updated**: 2026-02-17
**Status**: Sub-agent framework built, feature selection + architecture refactor next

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

### Phase 2 Results
- 88 total features, but overfitting kills it: 61.5% accuracy, -23.2% ROI
- Importance-based top-40 selection recovered: 63.6% accuracy, -2.9% ROI
- Key new useful features: `ml_vs_spread_gap`, `spread_pred_vs_line`
- **Conclusion**: need proper feature selection (RFECV) and architecture refactor

---

## In Progress

### Phase 3: Architecture Refactor — Separate Model from Betting Strategy

The model (probability estimation) and betting strategy (bet selection + sizing) are **two different problems** and must be evaluated independently.

#### Step 3a: Feature Selection with RFECV
- [ ] Implement RFECV (sklearn) with XGBoost estimator on training data
- [ ] Use temporal cross-validation (not random CV) to respect time ordering
- [ ] Evaluate on validation set — metric: log loss (not accuracy, not ROI)
- [ ] Output: a stable feature subset that generalizes
- [ ] Save selected features list to model artifact

#### Step 3b: Model Evaluation Module (`src/models/evaluate.py`)
- [ ] Separate from training — takes a trained model + data, outputs metrics
- [ ] **Model metrics only**: log loss, Brier score, calibration curve, reliability diagram
- [ ] Calibration table by probability bin (already exists, extract it)
- [ ] NO ROI simulation here — that belongs in betting strategy
- [ ] Compare models side-by-side (v1 vs v2 vs v3)

#### Step 3c: Betting Strategy Module (`src/betting/strategy.py`)
- [ ] Input: calibrated probabilities + market odds
- [ ] Separate from model training entirely
- [ ] Strategies to implement and compare:
  - Fractional Kelly (current approach, parameterized)
  - Fixed-stake with edge threshold
  - Kelly with different edge thresholds (sweep)
  - Confidence-weighted (bet more on high-confidence picks)
- [ ] Strategy evaluation: ROI, profit, max drawdown, Sharpe ratio, bet count
- [ ] Backtest on holdout with different strategies to find optimal
- [ ] This module is where "profitable or not" is decided

#### Step 3d: Clean Up `train.py`
- [ ] Remove `simulate_roi()` from train.py (move to strategy.py)
- [ ] train.py only: load data, select features, train model, calibrate, save
- [ ] Evaluation happens via evaluate.py
- [ ] ROI simulation happens via strategy.py

---

## Planned

### Phase 4: Model Improvements
- [ ] Hyperparameter tuning (after proper eval framework exists)
- [ ] Try different model architectures (LightGBM, logistic regression ensemble)
- [ ] More sub-agents: pace mismatch, home/away streaks, division rivalry
- [ ] Neural net stacking on top of sub-agent outputs

### Phase 5: Production Pipeline
- [ ] Mise-o-jeu screenshot parser (OCR odds extraction)
- [ ] End-to-end: screenshot -> odds -> model -> strategy -> sized picks
- [ ] Scrape 2023-2026 moneyline odds to extend holdout period

---

## Key Files

| File | Purpose | Status |
|------|---------|--------|
| `src/config.py` | Central config | Stable |
| `src/data/loader.py` | Data pipeline + feature engineering | Working, updated |
| `src/features/base.py` | Sub-agent base class | Stable |
| `src/features/registry.py` | Auto-discovers and runs agents | Stable |
| `src/features/spread_predictor.py` | Predicted margin features | Working |
| `src/features/market_disagreement.py` | Market signal comparison | Working |
| `src/features/situational.py` | Schedule/situational edges | Working |
| `src/models/train.py` | Training pipeline | Needs refactor (3d) |
| `src/models/evaluate.py` | Model evaluation | TO BUILD (3b) |
| `src/betting/kelly.py` | Kelly sizing math | Stable |
| `src/betting/strategy.py` | Betting strategy optimizer | TO BUILD (3c) |

---

## Decision Log

| Date | Decision | Rationale |
|------|----------|-----------|
| 2026-02-17 | Use RFECV not importance ranking | Top-N importance is model-specific, RFECV tests generalization |
| 2026-02-17 | Separate model eval from betting strategy | They're different optimization problems; conflating them hides which is failing |
| 2026-02-17 | Evaluate model on log loss + calibration, NOT ROI | ROI depends on betting strategy, not model quality |
| 2026-02-17 | Keep sub-agents modular | Registry pattern lets us add/remove agents easily |
| 2026-02-17 | Deduplicate at source (team_log + games) | Doubleheaders caused row multiplication in merges, 15GB+ memory |
