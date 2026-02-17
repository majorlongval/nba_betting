import pandas as pd
import numpy as np
import pickle
import os

def run_tonight_spread_sniper():
    print("--- 🏀 TONIGHT'S SPREAD SNIPER REPORT ---")
    
    # 1. Load the 60% Spread Sniper NN
    model_path = "projects/nba_betting/models/nba_spread_sniper_nn.pkl"
    with open(model_path, "rb") as f:
        data = pickle.load(f)
        nn = data['model']
        scaler = data['scaler']
        features = data['features']
        thresh = data['thresh']

    # 2. Construct Tonight's Input Vector (Manual fetch based on earlier audit)
    # Matchups: 
    # Hornets (-6.5) vs Pelicans (B2B)
    # Clippers (-2.5) vs 76ers (Rested)
    
    # We need: roll_sig_eff, roll_sig_reb, roll_PLUS_MINUS, is_b2b, SPREAD_LINE
    # Using recent rolling heuristics from our data rebuild
    
    games = [
        {
            'matchup': 'Pelicans @ Hornets',
            'data': {
                'roll_sig_eff': 1.15, 
                'roll_sig_reb': 44.5, 
                'roll_PLUS_MINUS': 3.2, 
                'is_b2b': 0, # Hornets are rested
                'SPREAD_LINE': -6.5
            }
        },
        {
            'matchup': '76ers @ Clippers',
            'data': {
                'roll_sig_eff': 1.12, 
                'roll_sig_reb': 42.1, 
                'roll_PLUS_MINUS': 5.5, 
                'is_b2b': 0, 
                'SPREAD_LINE': -2.5
            }
        }
    ]
    
    for game in games:
        X = pd.DataFrame([game['data']])[features]
        X_scaled = scaler.transform(X)
        prob = nn.predict_proba(X_scaled)[0][1]
        
        print(f"\n[{game['matchup']}]")
        print(f"Spread: {game['data']['SPREAD_LINE']}")
        print(f"NN Cover Probability: {prob:.2%}")
        
        if prob > thresh:
            print(f"🚀 VERDICT: SNIPER TRIGGERED (3 Units).")
        elif prob > 0.50:
            print(f"👍 VERDICT: LEAN (1 Unit).")
        else:
            print(f"❌ VERDICT: NO EDGE.")

if __name__ == "__main__":
    run_tonight_spread_sniper()
