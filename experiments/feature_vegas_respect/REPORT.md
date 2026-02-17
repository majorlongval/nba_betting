# 🧪 EXPERIMENT: The "Vegas Respect" Feature

## 📋 Hypothesis
Raw stats (Points, Rebounds) only tell half the story. The **Spread Line** tells us what the market *expected* to happen.
A team that scores 110 points might have played great (if expected to score 100) or terrible (if expected to score 120).
**Hypothesis:** Feeding V16 the **Rolling Spread Margin** (Actual Margin - Spread) will improve accuracy because it measures "Performance relative to Expectation."

## 🔬 Methodology
1.  **Baseline:** V16 (Raw Stats + Rest).
2.  **New Feature:** `ROLLING_COVER_MARGIN` (Avg of last 10 games).
3.  **Test:** Retrain V16 with this new feature on 2015-2023 data.
4.  **Evaluation:** Compare Validation Error (MAE) and Spread Accuracy against Baseline.

## 📊 Results (Pending)
*   **Baseline Spread Acc:** 49.43% (Validation)
*   **New Spread Acc:** [TBD]

## 📊 Results
*   **Baseline:** 49.24%
*   **New Feature:** 47.34%
*   **Delta:** -1.90%
