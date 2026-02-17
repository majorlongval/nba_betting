# NBA SIGNAL COMBINER (DEEP NEURAL NET)

## Current Status
- **Model:** `nba_spread_sniper_nn.pkl` (60.0% precision baseline).
- **Architecture:** MLPClassifier (8, 4) stacking specialist "votes" (Spread Sniper, Rest Specialist, Closer Logic, Blowout Sniper).
- **Integration:** Robotics-style Kalman Filter (Sensor Fusion) weighting based on specialist variance.

## Signal Sources
1. **Spread Sniper (60.0%):** Weighted NN (Rest + Efficiency).
2. **Rest Specialist (66.7%):** High-precision B2B/Rest edge detector.
3. **Closer Logic (55.0%):** Clutch-time efficiency (Last 5 mins, FT%, TOV).
4. **Blowout Sniper (71.0%):** Blowout form detection (XGBoost logic).

## Tomorrow's Objective
- [ ] Implement "Moneyline Probability Engine" (MLP mapping score margins to win probabilities).
- [ ] Connect `sensor_fusion.py` outputs directly to `orchestrator.py` dynamic unit sizing.
- [ ] Automate the "KD Adjustment" (Star Power Index) into the NN features to avoid manual score swings.
