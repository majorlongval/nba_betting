# 🧪 EXPERIMENT: The "Mini-Series" Sweep

## 📋 Hypothesis
Teams occasionally play "baseball style" mini-series (back-to-back games against the same opponent in the same city).
**Hypothesis:** The loser of Game 1 has a schematic advantage in Game 2 due to adjustments. It is hard to beat the same NBA team twice in 48 hours.
**Strategy:** Bet the **Loser of Game 1** to cover the spread in Game 2.

## 🔬 Methodology
1.  **Data:** `raw_games` (for schedule) + `odds` (for spread result).
2.  **Filter:**
    *   Sort by Team, Date.
    *   Find instances where `Opponent` matches `Previous_Opponent` AND `Venue` matches `Previous_Venue`.
3.  **Test:**
    *   If Team lost Game 1 -> Bet them in Game 2.

## 📊 Results (Pending)
*   **Sample Size:** [TBD]
*   **Adjustment Win Rate:** [TBD]
*   **ROI:** [TBD]

## 📊 Results (Home Teams)
*   **Loser Bounceback ROI:** +4.86%
*   **Winner Regression ROI:** -7.04%
