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

def audit_prod_combined():
    print("--- 🏛️ PRODUCTION (V14+V1) LEAK-FREE AUDIT (MARCH-JUNE 2024) ---")
    
    # 1. Load Data
    data_path = "projects/nba_betting/experiments/unified_brain/data/v14_features_audit.csv"
    v14_path = "projects/nba_betting/models/master_brain_v14_committee.pkl"
    
    df = pd.read_csv(data_path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    
    v14 = joblib.load(v14_path)
    v14_model = v14['model']
    v14_features = v14['features']
    v14_scaler = v14.get('scaler')
    
    # 2. Predict
    print("Simulating Pure Holdout Period...")
    X_v14 = df[v14_features]
    if v14_scaler: X_v14 = v14_scaler.transform(X_v14)
    
    df['V14_PROB'] = v14_model.predict_proba(X_v14)[:, 1]
    
    # 3. Daily Simulation
    bankroll = 1000.00
    
    # LEAKAGE FIX: Only use games after V14 training cut-off (March 5, 2024)
    pure_holdout_start = pd.to_datetime("2024-03-06")
    dates = df[df['GAME_DATE'] >= pure_holdout_start]['GAME_DATE'].unique()
    dates.sort()
    
    wins = 0
    losses = 0
    
    for date in dates:
        slate = df[df['GAME_DATE'] == date]
        potential_bets = []
        
        for _, row in slate.iterrows():
            # A. V14 Spread Bet
            p_cover = row['V14_PROB']
            if p_cover > 0.5:
                f = kelly_criterion(p_cover, 1.91) * 0.25
                win = (row['TARGET_PM'] + row['SPREAD_LINE']) > 0
                if f > 0: potential_bets.append({'odds': 1.91, 'f': f, 'win': win})
            else:
                p_away = 1 - p_cover
                f = kelly_criterion(p_away, 1.91) * 0.25
                win = (row['TARGET_PM'] + row['SPREAD_LINE']) < 0
                if f > 0: potential_bets.append({'odds': 1.91, 'f': f, 'win': win})
            
            # B. V1 Moneyline Bet
            p_ml = row['ML_PROB_V1']
            # Home ML
            f_h = kelly_criterion(p_ml, row['SYN_ML_H']) * 0.25
            if f_h > 0: potential_bets.append({'odds': row['SYN_ML_H'], 'f': f_h, 'win': row['TARGET_PM'] > 0})
            # Away ML
            f_a = kelly_criterion(1-p_ml, row['SYN_ML_A']) * 0.25
            if f_a > 0: potential_bets.append({'odds': row['SYN_ML_A'], 'f': f_a, 'win': row['TARGET_PM'] < 0})

        if not potential_bets: continue
        
        # Apply 10% Risk Cap
        total_f = sum(b['f'] for b in potential_bets)
        scale = 0.10 / total_f if total_f > 0.10 else 1.0
        
        daily_pnl = 0
        for b in potential_bets:
            stake = bankroll * b['f'] * scale
            if stake < 1.00: continue
            if b['win']:
                daily_pnl += stake * (b['odds'] - 1)
                wins += 1
            else:
                daily_pnl -= stake
                losses += 1
        bankroll += daily_pnl

    print("\n--- 💰 PURE HOLDOUT RESULTS (NO LEAKAGE) ---")
    print(f"Period: March 6, 2024 -> June 2024")
    print(f"Final Bankroll: ${bankroll:.2f}")
    print(f"Total ROI:     {((bankroll-1000)/1000):.2%}")
    print(f"Win Rate:      {(wins/(wins+losses)):.2%}")

if __name__ == "__main__":
    audit_prod_combined()
