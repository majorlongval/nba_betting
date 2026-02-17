# 🧪 EXPERIMENT: The "Zombie Home Court" Audit

## 📋 Hypothesis
Home Court Advantage (HCA) in the NBA has historically been valued at **+3.0 points**.
However, modern travel (private jets), standardized amenities, and less hostile crowds may have eroded this advantage.
**Hypothesis:** The market still prices HCA at ~2.5-3.0 pts, but its true value is closer to ~1.5-2.0 pts.
**Implication:** If HCA is overpriced, then **Road Underdogs** are systemically undervalued. Betting them to cover the spread should yield positive ROI.

## 🔬 Methodology
1.  **Data Source:** `oddsData.csv` (2008-2023).
2.  **Filter:** Select all games where `home/visitor` == `@` (Road Games).
3.  **Categories:**
    *   **Road Favorites:** (Spread < 0 for Road Team)
    *   **Road Underdogs:** (Spread > 0 for Road Team)
    *   **Deep Road Dogs:** (Spread > +6.5)
4.  **Strategy Test:**
    *   Calculate Win Rate (Cover %) for Road Underdogs.
    *   Calculate ROI.

## 📊 Results (Pending)
*   **Sample Size:** [TBD]
*   **HCA Value (Actual):** [TBD]
*   **Road Dog Win Rate:** [TBD]
*   **ROI:** [TBD]

## 📝 Conclusion
*   [TBD]

## 📊 Results (Executed 2026-02-06)
*   **Actual HCA Value:** 2.65 points
*   **Road Dog Win Rate:** 50.56% (ROI: -3.43%)
*   **Deep Dog (+7+) Win Rate:** 51.61% (ROI: -1.42%)

❌ **VERDICT:** No Edge. Market is efficient.
