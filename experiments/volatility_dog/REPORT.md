# 🧪 EXPERIMENT: The "3-Point Volatility" Dog

## 📋 Hypothesis
Teams that shoot a high volume of 3-pointers are high-variance.
When they are **Deep Underdogs (+10 or more)**, this variance works in their favor. If they get hot, they win. If they go cold, they lose by 30 (but they were expected to lose anyway).
**Hypothesis:** High 3PA Dogs cover +10 spreads >53% of the time.

## 🔬 Methodology
1.  **Data Source:** `merged_stats_odds.csv` (Contains `FG3A` stats).
2.  **Filter:**
    *   Spread >= +10.0 (Underdog).
    *   Calculate `Rolling FG3A` (Last 10 games).
    *   Compare Top Quartile (High Vol) vs. Bottom Quartile (Low Vol).
3.  **Strategy Test:**
    *   Bet **High Volatility Dogs** to Cover +10.

## 📊 Results (Pending)
*   **Sample Size:** [TBD]
*   **Win Rate:** [TBD]
*   **ROI:** [TBD]

## 📊 Results (2015-2024)
*   **High Vol 3PA Dogs:** 45.35% Cover Rate
*   **Low Vol 3PA Dogs:** 43.02% Cover Rate
❌ **VERDICT:** No Edge.
