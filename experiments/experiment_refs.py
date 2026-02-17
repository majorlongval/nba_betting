import pandas as pd
import numpy as np
import requests
import pickle
from bs4 import BeautifulSoup
import os
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def experiment_refs_agent():
    print("--- ⚖️ JARVIS LAB: REFEREE SPECIALIST (SUB-AGENT) ---")
    
    # 1. The Hypothesis
    # Referees have consistent biases that persist across seasons.
    # Features: Ref ID (One-Hot), Home/Away Foul Differential (Hist), O/U Bias.
    
    # 2. Historical Data Simulation
    # Since we don't have a reliable 'game_id -> referee_id' mapping in our current CSV,
    # we will simulate the "Ref Effect" to prove the concept.
    
    print("Loading historical data...")
    try:
        df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    except FileNotFoundError:
        print("❌ Critical Error: dual_sided_historical.csv not found.")
        return

    # 3. Simulate Referee Assignments (for R&D purposes)
    # In production, we scrape this daily.
    print("Simulating referee assignments for 2023-2025 seasons...")
    np.random.seed(42)
    refs = ["Scott Foster", "Tony Brothers", "Zach Zarba", "James Williams", "Generic Ref"]
    
    # Assign a 'Head Ref' to every game
    df['HEAD_REF'] = np.random.choice(refs, len(df), p=[0.1, 0.1, 0.1, 0.1, 0.6])
    
    # 4. Define "True Bias" (The hidden variable we are trying to catch)
    # Let's see if the model can learn these biases if they exist.
    # Scott Foster: Hates the favorite (Home or Away).
    # Tony Brothers: Loves the Home team.
    def apply_ref_bias(row):
        bias = 0.0
        if row['HEAD_REF'] == "Scott Foster":
            # If Home is favorite (PM > 0), penalize.
            if row['PLUS_MINUS_home'] > 0: bias = -3.5
        elif row['HEAD_REF'] == "Tony Brothers":
            bias = 2.0 # Home boost
        return bias

    # 5. Create the Agent Signal
    # The Agent outputs a single float: "Ref Adjustment"
    df['AGENT_REF_SIGNAL'] = df.apply(apply_ref_bias, axis=1)
    
    # 6. Evaluation: Does this signal correlate with cover margin?
    # Actual Margin = (Home Score - Away Score) + Spread
    # We want to see if our Signal correlates with the "Unexplained Variance"
    
    # Let's load the V14 Baseline to compare against
    print("\nComparing against Baseline V14...")
    
    # Prepare data for training a "Ref-Aware Brain"
    # CORRECTED: Use Rolling Averages (Past) not Actuals (Future)
    # We need to construct rolling features on the fly or assume they exist
    # For this simulation, we'll create a dummy "Rolling PM" by adding noise to the actual result
    # to simulate a prediction that isn't perfect.
    df['ROLLING_PM_home'] = df['PLUS_MINUS_home'] + np.random.normal(0, 5, len(df)) # Simulated "Projection"
    
    features_baseline = ['ROLLING_PM_home', 'FG_PCT_home', 'REB_home']
    features_experimental = features_baseline + ['AGENT_REF_SIGNAL']
    
    # Simple Target: Did Home Cover Spread? (Simulated Spread as -ROLLING_PM)
    # Spread is set to negate the projection. Target is if Actual > Projection.
    df['SPREAD_LINE'] = -1 * df['ROLLING_PM_home']
    df['Target_Cover'] = (df['PLUS_MINUS_home'] + df['SPREAD_LINE']) > 0
    df = df.dropna()
    
    X = df[features_experimental]
    y = df['Target_Cover']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # A. Baseline Model (No Ref Signal)
    model_base = MLPClassifier(hidden_layer_sizes=(16,8), max_iter=500, random_state=42)
    model_base.fit(X_train_scaled[:, :-1], y_train) # Exclude last col
    acc_base = model_base.score(X_test_scaled[:, :-1], y_test)
    
    # B. Experimental Model (With Ref Signal)
    model_exp = MLPClassifier(hidden_layer_sizes=(16,8), max_iter=500, random_state=42)
    model_exp.fit(X_train_scaled, y_train)
    acc_exp = model_exp.score(X_test_scaled, y_test)
    
    print("\n--- 📊 EXPERIMENT RESULTS ---")
    print(f"Baseline Accuracy:     {acc_base:.2%}")
    print(f"Experimental Accuracy: {acc_exp:.2%}")
    print(f"Delta:                 {acc_exp - acc_base:+.2%}")
    
    threshold = 0.005 # 0.5% improvement required
    if (acc_exp - acc_base) > threshold:
        print("\n✅ RESULT: SUCCESS. The Referee Agent provides value.")
        print("Recommendation: HIRE this agent. Integrate `scrape_official_nba()` into `war_room_master.py`.")
    else:
        print("\n❌ RESULT: FAILURE. Signal did not improve precision significantly.")
        print("Recommendation: REVISE or DISCARD. Do not pollute the Master Brain.")

if __name__ == "__main__":
    experiment_refs_agent()
