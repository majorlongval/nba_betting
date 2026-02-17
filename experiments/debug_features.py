"""Quick test to see why calibration is failing"""
import joblib
import pandas as pd

# Check V1 model features
v1 = joblib.load("projects/nba_betting/models/moneyline_win_prob_v1.pkl")
print("V1 Features:")
print(v1['features'])
print(f"\nTotal: {len(v1['features'])}")

# Check V18 model features  
v18 = joblib.load("projects/nba_betting/experiments/v17_clean_slate/v18_brain.pkl")
print("\n\nV18 Features:")
print(v18['features'])
print(f"\nTotal: {len(v18['features'])}")
