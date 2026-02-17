# NBA Model Testing Engine - Blueprint & Roadmap

## Objective
Build a "continuous improvement engine" that iteratively adds features to an XGBoost model, optimizes hyperparameters via GridSearchCV, and benchmarks against the previous "Best Model."

## The "Testing Engine" Workflow
1. **Feature Engineering:** Research or brainstorm a new feature (semantic/technical).
2. **The Loop:**
    - Calculate rolling stats for the new feature.
    - Train XGBoost with GridSearchCV.
    - Apply Time-Decay weights (favoring recent games).
    - Save the model (`.pkl`) and log all metrics.
3. **Validation:** Compare `Precision` against the current champion.

## Series 3: The "Professional Grade" Engine
- [x] **Loop 3.1:** Data Alignment (Home vs Away stats in one row).
- [x] **Loop 3.2:** RFECV selection (21 features).
- [x] **Loop 3.3:** Hyperparameter tuning (50% precision baseline).
- [ ] **Loop 3.7:** Implement the "Total Points" predictor (Over/Under Engine).
- [ ] **Loop 3.8:** Totals-to-Spread Correlation (Does a high O/U edge predict underdog covers?).
- [x] **Loop 3.9:** Moneyline Probability Engine (Win probability for Kelly Criterion).
    - Trained MLP Classifier on leak-free rolling stats.
    - Achieved 61.7% accuracy on 2024-25 calibration set.
    - Saved as `models/moneyline_win_prob_v2.pkl`.
- [x] **Loop 3.10:** NBA Closer Logic (Final 5 mins, FT%, Late-game TOV).
    - Targeted final 5 minutes of games (Clutch Stats).
    - Analyzed FT% and Late-Game Turnover rates for 2025-26.
    - Created 'Closer Score' (0-10) in `closer_logic.py`.
    - Integrated into `orchestrator.py` to adjust spread confidence units.
- [ ] **Phase 4:** UI Integration. Combine JARVIS engines with Jordan's GitHub/Google AI Studio frontend.

## Knowledge Capture
- **Pickling:** All models must be saved in `projects/nba_betting/models/`.
- **Traceability:** Maintain `EXPERIMENT_LOG.md` as the source of truth for every Wigum loop.
- **Model Evolution:** If a new feature decreases precision, discard it and try a different branch.
