# 🛡️ THE IRON CURTAIN PROTOCOL (LEAKAGE PREVENTION)

To ensure the integrity of the War Room and prevent "Backtest Heroes" (models that look good in history but fail in reality), I will follow these unbreakable rules:

## 1. PHYSICAL SEPARATION
- **TRAINING_GROUNDS/**: Contains data ONLY up to **Sept 30, 2023**. This is the only folder a training script is allowed to touch.
- **THE_VAULT_LOCKED/**: Contains the **2023-2024 Audit Season**. This folder is strictly **READ-ONLY** for validation scripts. It must NEVER be used in a `model.fit()` call.

## 2. CHRONOLOGICAL INTEGRITY
- Any time-series feature (Rolling Averages, Streaks) MUST be calculated using a `.shift(1)` method.
- The model must NEVER see the current game's stats before making a prediction.

## 3. THE "GOLDEN TEST" RULE
- A model is only considered "Production Ready" if it passes a blind audit on **THE_VAULT_LOCKED** with:
    - Accurate KNN-derived Synthetic Odds.
    - Realistic betting rules ($1 floor, 10% risk cap).
    - Positive ROI.

## 4. EXPERIMENT ISOLATION
- Every work session must be documented in a new `projects/nba_betting/experiments/EXP_NAME/` folder.
- Each experiment must include a `REPORT.md` that lists the training date range and the validation date range explicitly.

---
*Signed: Jarvis (Feb 6, 2026)*
