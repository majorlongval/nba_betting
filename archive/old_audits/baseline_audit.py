import pandas as pd
import numpy as np

def audit_baselines():
    print("--- 🏀 NBA BASELINE AUDIT: REALITY CHECK ---")
    
    # 1. Load Data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    
    # 2. Calculate Raw Home Win Rate (Moneyline Baseline)
    home_wins = (df['PLUS_MINUS_home'] > 0).sum()
    total_games = len(df)
    ml_baseline = home_wins / total_games
    
    print(f"Historical Home Win Rate (ML): {ml_baseline:.2%}")
    
    # 3. Calculate Our Model's Edge over Baseline
    model_prec = 0.6082
    edge = model_prec - ml_baseline
    
    print(f"Model Precision: {model_prec:.2%}")
    print(f"Actual Edge over 'Just Pick Home': {edge:.2%}")
    
    # 4. Check 'Spread' Baseline (Should be ~50%)
    # Note: We need historical spread data to be precise, but standard is 50%.
    # If our model hits 60% on SPREAD, that would be the Holy Grail.
    
    if edge < 0.02:
        print("\n📉 REALITY CHECK: The model is mostly just riding the Home Court Advantage.")
    else:
        print("\n✅ VALIDATION: The model is finding 2%+ value beyond just picking the home team.")

if __name__ == "__main__":
    audit_baselines()
