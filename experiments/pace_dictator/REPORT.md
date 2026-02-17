# 🧪 EXPERIMENT: The "Pace Dictator"

## 📋 Hypothesis
In a "Clash of Styles" (Fast vs. Slow), the Slower team usually dictates the tempo.
*   **Fast Team:** Wants 105+ possessions.
*   **Slow Team:** Wants <96 possessions.
*   **Logic:** The Slow team can force a half-court game by using the full shot clock. The Fast team cannot force the Slow team to shoot quickly.
*   **Hypothesis:** Top 5 Pace vs. Bottom 5 Pace goes **UNDER** the Total.

## 🔬 Methodology
1.  **Data Source:** `raw_games` (to calc Pace) + `oddsData` (Totals).
2.  **Metric:** Pace = `(FGA + 0.44*FTA + TOV) / MIN`.
3.  **Strategy Test:**
    *   Identify games with `Pace_Gap > 8.0` (Fast vs Slow).
    *   Bet **UNDER**.

## 📊 Results (Pending)
*   **Sample Size:** [TBD]
*   **Under Rate:** [TBD]
*   **ROI:** [TBD]

## 📊 Results (Gap > 6.0)
*   **Sample Size:** 0
*   **Under Rate:** nan%
*   **ROI:** +nan%
❌ **VERDICT:** No Edge.

## 📊 Results (Gap > 6.0)
*   **Sample Size:** 1886
*   **Under Rate:** 49.79%
*   **ROI:** -4.91%
❌ **VERDICT:** No Edge.
