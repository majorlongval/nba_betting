# 🧪 EXPERIMENT: The "Fatigue Price" Audit

## 📋 Hypothesis
The NBA betting market underestimates the impact of severe schedule fatigue, specifically the "3-in-4" (3rd game in 4 nights) scenario. While simple Back-to-Backs (B2B) are priced in, the cumulative fatigue of 3 games in 96 hours creates a "dead legs" effect that the spread does not fully capture.

## 🔬 Methodology
1.  **Data Source:** `oddsData.csv` (2008-2023).
2.  **Feature Engineering:**
    *   Sort games chronologically by Team.
    *   Calculate `Rest Days` (Days since last game - 1).
    *   Identify `3-in-4` Sequences: If (Game_Date - Date_of_Game_2_Games_Ago) <= 3 days.
3.  **Strategy Test:**
    *   **Condition:** Identify a team in a `3-in-4` scenario.
    *   **Action:** Bet **AGAINST** them on the Spread.
    *   **Outcome:** Calculate Win Rate and ROI.

## 📊 Results (To Be Populated)
*   **Sample Size:** [TBD]
*   **Win Rate (Fading 3-in-4):** [TBD]
*   **ROI:** [TBD]

## 📝 Conclusion
*   [TBD]
