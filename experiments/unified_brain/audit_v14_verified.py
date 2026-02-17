import pandas as pd
import numpy as np
import joblib
import os

def kelly_criterion(p, odds):
    if odds <= 1: return 0
    b = odds - 1
    q = 1 - p
    f_star = (b * p - q) / b
    return max(0, f_star)

def audit_v14_verified():
    print("--- 🏛️ V14 VERIFIED AUDIT (ACCURATE ODDS + REALISTIC RULES) ---")
    print("Rules: 1/4 Kelly, 10% Max Daily Risk, $1 Minimum Bet")
    
    # 1. Load Data & Model
    data_path = "projects/nba_betting/experiments/unified_brain/data/v14_features_audit.csv"
    model_path = "projects/nba_betting/models/master_brain_v14_committee.pkl"
    
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found. Builder still running?")
        return

    df = pd.read_csv(data_path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    brain = joblib.load(model_path)
    
    # Check if V14 is a dict or a model
    if isinstance(brain, dict):
        model = brain['model']
        features = brain['features']
        scaler = brain.get('scaler')
    else:
        model = brain
        features = ['SPREAD_LINE', 'math_edge', 'ml_prob', 'eff_diff', 'reb_diff', 'bounceback_sum']
        scaler = None
    
    # 2. Predict All First
    print("Generating Predictions...")
    X = df[features]
    if scaler:
        X = scaler.transform(X)
    
    # V14 is a classifier. [0] = Not cover, [1] = Cover.
    # p is the probability of covering the spread.
    df['PRED_PROB'] = model.predict_proba(X)[:, 1]
    
    # 3. Simulate Daily Slates
    bankroll = 1000.00
    dates = df['GAME_DATE'].unique()
    dates.sort()
    
    total_bets = 0
    wins = 0
    losses = 0
    
    for date in dates:
        slate = df[df['GAME_DATE'] == date].copy()
        active_bets = []
        
        for _, row in slate.iterrows():
            p_cover = row['PRED_PROB']
            
            # Strategy: Only bet if p > 0.55 (Sharp) or p < 0.45 (Fade)
            # Actually, standard Kelly will naturally size small if p is near 0.5.
            
            # Spread Bet (Home)
            if p_cover > 0.5:
                f = kelly_criterion(p_cover, 1.91) * 0.25
                if f > 0:
                    win = (row['TARGET_PM'] + row['SPREAD_LINE']) > 0
                    active_bets.append({'odds': 1.91, 'f': f, 'win': win})
            else:
                p_away = 1 - p_cover
                f = kelly_criterion(p_away, 1.91) * 0.25
                if f > 0:
                    win = (row['TARGET_PM'] + row['SPREAD_LINE']) < 0
                    active_bets.append({'odds': 1.91, 'f': f, 'win': win})

        if not active_bets: continue
        
        # 10% Risk Cap
        total_f = sum(b['f'] for b in active_bets)
        scale_factor = 0.10 / total_f if total_f > 0.10 else 1.0
            
        daily_pnl = 0
        for bet in active_bets:
            stake = bankroll * bet['f'] * scale_factor
            if stake < 1.00: continue
            
            total_bets += 1
            if bet['win']:
                daily_pnl += stake * (bet['odds'] - 1)
                wins += 1
            else:
                daily_pnl -= stake
                losses += 1
        
        bankroll += daily_pnl

    print("\n--- 💰 V14 VERIFIED AUDIT RESULTS (2023-24) ---")
    print(f"Total Bets: {total_bets}")
    print(f"Win Rate:   {(wins/(wins+losses) if wins+losses>0 else 0):.2%}")
    print(f"Final Bankroll: ${bankroll:.2f} (Start $1000)")
    print(f"ROI: {((bankroll-1000)/1000):.2%}")

if __name__ == "__main__":
    audit_v14_verified()
