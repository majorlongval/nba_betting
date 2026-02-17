# 🧪 EXPERIMENT: The "Embarrassment Bounce-Back"

## 📋 Hypothesis
NBA players have pride. When a team loses by **25+ points**, they are humiliated. In the very next game, they focus intensely on defense and effort to "wash the taste out of their mouths."
**Hypothesis:** Betting the **SPREAD** on a team coming off a 25+ pt loss yields positive ROI.

## 🔬 Methodology
1.  **Data Source:** `merged_stats_odds.csv`.
2.  **Logic:**
    *   Sort by Team, Date.
    *   Identify `Previous Margin` <= -25.
    *   Check `Current Game Coverage`.
3.  **Strategy Test:**
    *   Bet Team to Cover Spread.

## 📊 Results (Pending)
*   **Sample Size:** [TBD]
*   **Win Rate:** [TBD]
*   **ROI:** [TBD]

## 📊 Results (Home Teams Only)
*   **Sample Size:** 403
*   **Win Rate:** 51.12%
*   **ROI:** -2.37%
❌ **VERDICT:** No Edge.
