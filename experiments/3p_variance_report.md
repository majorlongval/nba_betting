# 🧪 EXPERIMENT REPORT: 3-Point Variance Shield

## Hypothesis
Teams with high 3-Point Attempt Rates (3PAR) introduce higher variance, making them harder to predict, thus we should "shield" (fade) them.

## Methodology (Jord Calibration Logic)
- **Train:** 2021-22, 2022-23 Seasons.
- **Test (-2):** 2023-24 Season.
- **Calibrate (-1):** 2024-25 Season.

## Results
1. **The Shield (Hard Filter):**
   - Faded the top 25% of games by 3PAR (> 0.4100).
   - **Baseline Precision:** 77.64%
   - **Shielded Precision:** 76.28%
   - **Result:** **FAILED**. Precision dropped by -1.36%.

2. **The Feature (Retraining):**
   - Added `h_r_3par` and `a_r_3par` as direct features to the Moneyline Engine.
   - **Baseline Accuracy:** 61.74%
   - **3PAR-Enhanced Accuracy:** 59.93%
   - **Result:** **FAILED**. Accuracy dropped by nearly 2%.

## Conclusion
3-Point volume is a **distractor** for the current Neural Net architecture. The model performs better when focusing on overall efficiency and margin stats rather than specific shot distribution. 

**Recommendation:** Do not integrate 3PAR features into the production Master Brain.

---
*Logged by JarvisV2 on 2026-02-07*
