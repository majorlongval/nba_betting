# 🧪 JARVIS NBA EXPERIMENT LOG (FEB 4, 2026)

## 🎯 OBJECTIVE: Bridge the 1.3% Gap to Professional Profitability
Current V7 Stacked Precision: 53.24%. Goal: 55%+ Precision.

---

## 🚀 THE 10 "V7 REFINEMENT" EXPERIMENTS

### 1. ⚖️ Referee Specialist Integration
- **Hypothesis:** Home Team/Underdog bias from crews (Scott Foster/Tony Brothers) swings outcomes by 1.5-2.0 points.
- **Engine:** `experiment_refs.py`.

### 2. 🪤 The "Trap Line" Detector
- **Hypothesis:** Games where the Jarvis Projection differs from Vegas by >5.0 points are "Trap Lines." We should train a binary classifier to identify if the model or Vegas is right in these outliers.

### 3. 👤 Bench "Shadow Score" (V2)
- **Hypothesis:** Teams with Top 10 Bench Efficiency cover spreads more often when stars are scratched than teams with high-top-heavy usage.

### 4. ✈️ Travel Fatigue Burnout Map
- **Hypothesis:** `miles_traveled_last_7d` + `timezone_swings` creates a linear drop in 4th-quarter defensive efficiency.

### 5. 🏠 B2B Home-Coming Inversion
- **Hypothesis:** Teams playing the 2nd night of a B2B *after returning home from a road trip* cover at a higher rate than teams playing 3 straight on the road.

### 6. ⏳ Time-Decay Reinforcement
- **Hypothesis:** Weighting games from the last 30 days at 2x importance vs. games from 2 years ago will capture "current form" more accurately than standard averages.

### 7. 😤 Blowout Bounce-Back 2.0
- **Hypothesis:** A team coming off a 25+ point home loss is statistically "embarrassed" and shows a +3.5 point performance surge in the next 1st quarter.

### 8. 📈 Live Odds Velocity Agent
- **Hypothesis:** If the line moves *away* from our projection by 1.0+ point, it indicates "Sharp Money" knows something we don't. We should use this movement as a confidence dampener.

### 9. 📅 Seasonal "Effort" Partitioning
- **Hypothesis:** Early-season (experimental) vs. Post-All-Star (playoff push) metrics are fundamentally different. Training separate DNN weights for these two "NBA Seasons" will reduce noise.

### 10. 🧮 Kelly-Weighted Training
- **Hypothesis:** Training the DNN using a loss function weighted by our potential Kelly stake will force the model to be hyper-accurate on the high-value plays we actually bet.

---

## 🛠️ NEXT STEP: Experiment #1
I will now integrate the **Referee Knowledge Base** into the V7 features to see if it stabilizes that 53% precision.
