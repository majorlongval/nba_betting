# 🧠 PROJECT MANHATTAN: BRAIN V16 (UNIFIED ARCHITECTURE)

## 🎯 THE GOAL
Move from "Fragmented Models" (ML Model + Spread Model + Totals Model) to a **Single Unified Intelligence** that predicts the **Final Score Margin**.

## 🏗️ ARCHITECTURE: "SENSOR FUSION"
Instead of asking "Do they cover -3.5?", we ask "What is the exact score?"

### 1. INPUTS (The Sub-Agents)
The inputs are not raw stats, but **Expert Opinions** from our Sub-Agent Committee:
- `Rest Agent`: "Home team is tired (-2.5 pts)"
- `Ref Agent`: "Scott Foster is officiating (-1.5 pts for Home)"
- `Matchup Agent`: "Home has huge Rebounding Edge (+4.0 pts)"
- `Market Agent`: "Line is moving against Home (-1.0 confidence)"

### 2. THE CORE (Deep Neural Network)
A Multi-Layer Perceptron (MLP) or Transformer that learns the non-linear interactions between these expert opinions.
*Example: It learns that "Tired Home Team" + "Scott Foster" = Massive Blowout Loss.*

### 3. OUTPUTS (Multi-Head)
The network doesn't output "Win/Loss". It outputs **Distributions**:
- **Head A (Home Score):** Predicted Points (e.g., 112.5)
- **Head B (Away Score):** Predicted Points (e.g., 105.0)
- **Head C (Variance):** Confidence/Uncertainty (e.g., +/- 8.5 pts)

## 🛡️ THE SAFETY PROTOCOL (NO LEAKAGE)
To ensure V16 works in reality, we strictly enforce data separation.

### 🔒 THE VAULT (Audit Season)
- **Season:** 2023-2024 Regular Season.
- **Status:** **LOCKED.**
- The model NEVER sees this data during training.
- We only run the model on this data ONE TIME at the very end to "Grade" it.

### 🏋️ TRAINING GROUND
- **Seasons:** 2015-2023.
- This is where the model learns.

## 🧪 HYPOTHESIS: "THE UNIFIED THEORY"
If we predict the **Score Margin** accurately, we effectively "solve" betting.
- **Moneyline:** Probability that Margin > 0.
- **Spread:** Probability that Margin > Spread Line.
- **Totals:** Sum of Predicted Scores.

This creates mathematically **consistent** probabilities for Kelly Staking.
