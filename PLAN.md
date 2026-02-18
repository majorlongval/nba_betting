# NBA Betting Model — Development Plan

**Last updated**: 2026-02-18
**Status**: Phase 5 complete. Rolling stats + market odds cannot beat the market on moneylines OR alt lines. **Next direction: replace raw rolling stats with advanced efficiency metrics** (ORTG, DRTG, Four Factors, pace-adjusted stats) computed from `dual_sided_2014_2025.csv` box scores, then test if they add signal beyond the market.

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
- **15 features** selected by RFECV (from 92). Key survivors:
  - Market: home/away implied prob, decimal odds, home_vig_share, favorite_magnitude
  - Sub-agent: ml_vs_spread_gap, spread_pred_vs_line, spread_pred_confidence
  - Rolling: diff_margin_roll10, diff_win_roll10, a_win_roll10
- **Calibration comparison**: raw > Platt > isotonic (raw model 0.6393 beats Platt 0.6427)
- **Model quality** (holdout, raw): 63.7% acc, **0.6393 log loss**, 0.2239 Brier, 5.2% avg cal error
- **Betting strategies** (holdout, raw probs):
  - f=0.10, edge>1%: **+8.1% ROI, 332 bets, Sharpe 2.15** ← BEST
  - Aggressive f=0.50, edge>1%: +3.5% ROI, 332 bets, Sharpe 2.15
  - Fixed 1u, edge>2%: +3.1% ROI, 239 bets
  - Selective edge>7%: +18.6% ROI, 53 bets
- **Key insight**: raw probabilities + low edge threshold + many bets = best Sharpe
- **Calibration issue**: low-prob bin (0-30%) predicts 24% but actual 45%
- **Pace mismatch agent**: built (4 features), RFECV dropped all — market already prices tempo

---

## Next Up

### Phase 4: Improve Model

#### Step 4a: Hyperparameter Tuning ✓
- [x] Install optuna, `src/models/tune.py` — Bayesian optimization, 100 trials
- [x] Objective: validation log loss with 15 RFECV features fixed
- [x] Best params: max_depth=3, lr=0.12, gamma=2.75, min_child_weight=9, subsample=0.73
- [x] v3 holdout: **0.6361 log loss** (v2: 0.6393), **0.2224 Brier** (v2: 0.2239), **64.2% acc**
- [x] Best ROI: +8.4% (f=0.10, edge>1%, 186 bets). All configs profitable.
- [x] Key insight: model wants to be simpler (depth 3 > depth 4, heavy gamma pruning)

#### Step 4b: More Sub-Agents ✓
- [x] ATS performance agent: 7 features, **1 survived RFECV** (diff_ats_margin_10)
- [x] Trend/trajectory agent: 7 features, **0 survived** (all dropped)
- [x] Opponent-adjusted agent: 7 features, **1 survived RFECV** (diff_adj_margin_10)
- [x] v4 holdout: 0.6362 log loss (flat vs v3), 64.3% acc
- [x] Betting ROI: +27.3% conservative (f=0.10, edge>3%), +13.8% default Kelly
- [x] Caution: ROI jump may be noise — model quality metrics barely changed

#### Step 4c: Ensemble / Stacking ✓
- [x] LightGBM: 0.6368 log loss, 64.6% acc, 4.7% cal error (very close to XGB)
- [x] Logistic Regression: 0.6492 log loss, 62.7% acc (weakest — drags ensembles down)
- [x] Avg-2 (XGB+LGBM): 0.6364 log loss — tied with standalone XGB
- [x] Avg-3 (all 3): 0.6370 — LR inclusion hurts
- [x] Stacked meta-learner: 0.6422 — worse than base models (cal set too small)
- [x] **Result: no gain from ensembling**. Models learn same patterns from same features.
- [x] XGBoost v4 remains the best model. Saved ensemble artifact to `ensemble_v1.pkl`.

#### Step 4d: Extend Holdout Data ✓
- [x] Integrated oddsportal 2024-25 season (437 games) + dual_sided gap bridge
- [x] Built `src/data/extend_holdout.py` — merges 3 data sources
- [x] v3 model on extended holdout: 0.6267 log loss (good), **-9.5% ROI** (bad)
  - 4 of 15 features zeroed out (spread-dependent) — unfair test
- [x] Retrained v5 (no-spread, 10 features) for fair comparison:
  - Original holdout: 0.6378 log loss, **+10.5% ROI** ← works
  - Extended holdout: **0.5731 log loss** (better!), **-27.0% ROI** ← fails
  - Model probabilities are well-calibrated, but betting finds false edges
- [x] **Root cause**: likely vig structure mismatch between data sources
  - oddsData (training/original holdout) and oddsportal (extended) have different odds
  - Model identifies "edges" that are artifacts of the data source, not real edges
- [x] **Conclusion**: need same-source data to validate properly, OR make model robust to vig differences

#### Step 4e: Investigate Vig Robustness ✓
- [x] Compared odds distributions: oddsportal has wider spread (std 1.51 vs 0.79)
- [x] Vig difference is small (+0.83%) and NOT the primary cause
- [x] Model is fundamentally an underdog bettor (avg 38% pred prob, avg 3.8x odds)
- [x] +34% ROI on longshots in original holdout was likely noise (149 bets)
- [x] On extended holdout: 40-50% pred range is 11.5% overconfident
- [x] Edge detection correlates 2x more with odds extremity on extended data
- [x] **Root cause**: learned odds-specific patterns that don't transfer across distributions

#### Step 4f: Odds-Free Model ✓
- [x] Trained 10-feature model using ONLY rolling stats + sub-agent features (no odds)
- [x] Market baseline (just pick the favorite) beats the model on every metric:
  - Original: market 0.6390 log loss vs model 0.6527
  - Extended: market 0.5618 log loss vs model 0.6439
- [x] **CONCLUSION: non-market features add ZERO predictive value**
- [x] The market already prices in everything our rolling stats capture
- [x] Previous profitability came from odds-interaction artifacts, not real signal

### Phase 4 — Key Takeaway
The current feature set (rolling team stats, schedule, ATS, momentum, etc.) cannot beat
the market. These are "table stakes" features that every bettor and model already knows.
To find real edges, we need fundamentally different information:
1. **Real-time lineup/injury data** — odds set hours before game, lineups announced 30 min before
2. **Player-level matchup data** — specific player A vs defender B
3. **Market microstructure** — line movement, sharp money, public vs sharp betting %
4. **Live/in-game data** — first quarter results predicting game outcome (live betting)
5. **Cross-market arbitrage** — Mise-o-jeu vs Pinnacle pricing differences

---

## Planned

### Phase 5: Spread Distribution Model for Alt Line Exploitation ← ACTIVE

**Why this approach**:
- Main moneyline market is efficient — rolling stats add zero value beyond odds (Phase 4f)
- Alt lines are LESS efficiently priced: less sharp action, wider margins, slower updates
- If we predict the DISTRIBUTION of margins (not just "who wins"), we can identify mispriced alt lines
- Example: model says 60% chance game decided by 7+ → alt line -6.5 at +110 (implied 47.6%) → edge 12.4%
- User has access to alt lines on Mise-o-jeu
- Don't need historical alt line data — just need a good margin distribution model

**Approach — Spread Distribution Predictor**:
1. Train a model to predict margin of victory DISTRIBUTION (not just mean)
   - Use quantile regression or distributional model (e.g., XGBoost with quantile loss)
   - Or: predict mean + std of margin, assume normal distribution
   - Training data: oddsData.csv has 18K+ games with actual scores + spreads
2. For any game, output: P(margin > X) for various X values (-10, -7, -5, -3, -1, +1, +3, +5, +7, +10)
3. This gives probability for EACH alt line threshold
4. Compare to alt line odds → find edges → Kelly sizing

**Steps**:
- [x] Step 5a: Build margin distribution model (`src/models/train_margin_dist.py`)
  - XGBoost regressor + Gaussian wrapper (N(model_pred, 13.85 pts))
  - Holdout RMSE 12.62 vs market RMSE 12.57 — **essentially tied**
  - Model predicts ~same as spread (0.94 correlation with market line)
  - Alt line simulation: 63-84% correct direction — but mostly just agreeing with favorites
- [x] Step 5b/5c: Alt line backtest (`src/models/backtest_alt_lines.py`)
  - Compared model P(margin > X) vs market P(margin > X) at 15 thresholds
  - Mean edge: -0.002 to -0.004 (near zero, centered at zero)
  - Combined strategy: **negative ROI at all min-edge settings (-10% to -16%)**
  - Calibration inverted at extreme thresholds — edges are noise, not signal
  - **CONCLUSION: rolling stats + sub-agents add ZERO information beyond the spread line**
- [ ] Step 5d: DEPRIORITIZED — no edge to exploit with current features
- [ ] Step 5e: DEPRIORITIZED

### Phase 5 — Key Takeaway
**The spread is already the best predictor of margin.** Our model essentially learns the spread from the rolling stats + moneyline odds. No exploitable alt-line edge exists with public box score data.

To find real edges, we need fundamentally different information (same conclusion as Phase 4 for moneylines):
1. **Injury/lineup data** — NBA lineups announced 30 min before tip-off, well after odds are set
2. **Player-level impact models** — how much does missing player X change expected margin?
3. **Historical alt line odds** — scrape Mise-o-jeu alt line history to find structural biases
4. **Market microstructure** — line movement, sharp money detection

**Key insight from legacy code**:
- OpenClaw had a "spread→brain" cascade: predict margin first, then use predicted margin to predict moneyline
- The cascade approach can work HERE because alt lines are a spread product, not a moneyline product
- Legacy files: `archive/train_spread_brain.py`, `experiments/exp15_ensemble_spread.py`

---

## Phase 6: Advanced Efficiency Metrics ← NEXT

### Motivation
Current rolling features (`pts_for`, `pts_against`, `margin`, `win`, `total_pts`) are the most basic possible stats. Research shows that **pace-adjusted efficiency metrics** are better predictors of future team performance because they remove noise from game pace and opponent quality:

- **ORTG** (Offensive Rating): points scored per 100 possessions — better than raw PPG
- **DRTG** (Defensive Rating): points allowed per 100 possessions — better than raw pts against
- **Net Rating (NRtg)**: ORTG - DRTG — better than raw margin
- **Four Factors** (Dean Oliver): eFG%, TOV%, OREB%, FT Rate — directly explain wins
- **Pace**: possessions per 48 min — needed to adjust all efficiency stats
- **TS%** (True Shooting): accounts for 3-pointers and FTs
- **Opponent-adjusted metrics**: a team's ORTG vs opponent's avg DRTG

### Data available
`data/dual_sided_2014_2025.csv` — 13,500+ games with box scores (FGA, FTA, FGM, 3PM, REB, etc.).
`data/oddsData.csv` — 18,600 games with scores + odds (2007-2023). Scores-only → can compute pace from scores + possessions if we have FGA/FTA.

### Plan
- **Step 6a**: Audit `dual_sided_2014_2025.csv` — list exact columns available, date range, team name format
- **Step 6b**: Compute advanced metrics from box scores:
  - Possessions = FGA + 0.44×FTA - OREB + TOV (per team per game)
  - ORTG = 100 × PTS / Possessions
  - DRTG = 100 × OppPTS / OppPossessions
  - NRtg = ORTG - DRTG
  - eFG% = (FGM + 0.5×3PM) / FGA
  - Four Factors: eFG%, TOV%, OREB%, FT/FGA
- **Step 6c**: Build rolling versions (5-game, 10-game) with `.shift(1)` leakage prevention
- **Step 6d**: Merge with odds data (overlap is 2014-2023 ~9 years), join on date+team
- **Step 6e**: Train odds-free model using ONLY these advanced metrics → test if >50% accuracy
- **Step 6f**: Train combined model (advanced metrics + market odds) → test if beats current v4 model

### Key question
Do advanced efficiency metrics (ORTG/DRTG/Four Factors) add signal beyond what the spread already captures? Phase 4f showed raw stats don't — but efficiency metrics may be less perfectly priced by the market, especially for teams with unusual pace or four-factor profiles.

### Legacy note
- `agents/agent_pace.py` computed pace as `FGA + 0.44×FTA - OREB + TOV` — same formula, can reuse
- `data/dual_sided_2014_2025.csv` has no odds, but can be joined with `oddsData.csv` on date+team

---

## Other future edge sources (not yet started)
- [ ] Injury/lineup edge: scrape injury reports → predict impact on margin
- [ ] Line movement: track odds changes → detect sharp money
- [ ] Referee assignments: NBA.com ref data → historical ref tendencies
- [ ] Star fatigue: NBA API player minutes → fatigue index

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
