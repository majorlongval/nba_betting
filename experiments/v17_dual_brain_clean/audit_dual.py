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

def audit_dual_clean():
    print("\n--- 🏛️ DUAL BRAIN CLEAN AUDIT (2023-2024) ---")
    
    # 1. Load Models & Data
    model_dir = "projects/nba_betting/experiments/v17_dual_brain_clean"
    audit_path = "projects/nba_betting/THE_VAULT_LOCKED/v16_features_audit_v2.csv"
    
    ml_data = joblib.load(f"{model_dir}/model_ml_clean.pkl")
    spread_data = joblib.load(f"{model_dir}/model_spread_clean.pkl")
    
    ml_model = ml_data['model']
    spread_model = spread_data['model']
    features = ml_data['features']
    
    df = pd.read_csv(audit_path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    
    # 2. Predict
    X = df[features]
    df['PROB_ML_H'] = ml_model.predict_proba(X)[:, 1]
    df['PROB_SPREAD_H'] = spread_model.predict_proba(X)[:, 1]
    
    # 3. Simulate Daily Betting
    bankroll = 1000.00
    dates = df['GAME_DATE'].unique()
    dates.sort()
    
    wins_s = 0
    losses_s = 0
    wins_m = 0
    losses_m = 0
    
    for date in dates:
        slate = df[df['GAME_DATE'] == date]
        potential_bets = []
        
        for _, row in slate.iterrows():
            # A. Spread
            p_s = row['PROB_SPREAD_H']
            if p_s > 0.5:
                f = kelly_criterion(p_s, 1.91) * 0.25
                if f > 0: potential_bets.append({'odds': 1.91, 'f': f, 'win': (row['TARGET_PM_HOME'] + row['SPREAD_LINE']) > 0, 'type': 'S'})
            else:
                f = kelly_criterion(1-p_s, 1.91) * 0.25
                if f > 0: potential_bets.append({'odds': 1.91, 'f': f, 'win': (row['TARGET_PM_HOME'] + row['SPREAD_LINE']) < 0, 'type': 'S'})
            
            # B. ML
            p_m = row['PROB_ML_H']
            f_h = kelly_criterion(p_m, row['SYNTHETIC_ML_HOME']) * 0.25
            if f_h > 0: potential_bets.append({'odds': row['SYNTHETIC_ML_HOME'], 'f': f_h, 'win': row['TARGET_PM_HOME'] > 0, 'type': 'M'})
            f_a = kelly_criterion(1-p_m, row['SYNTHETIC_ML_AWAY']) * 0.25
            if f_a > 0: potential_bets.append({'odds': row['SYNTHETIC_ML_AWAY'], 'f': f_a, 'win': row['TARGET_PM_HOME'] < 0, 'type': 'M'})

        if not potential_bets: continue
        total_f = sum(b['f'] for b in potential_bets)
        scale = 0.10 / total_f if total_f > 0.10 else 1.0
        
        for b in potential_bets:
            stake = bankroll * b['f'] * scale
            if stake < 1.00: continue
            if b['win']:
                bankroll += stake * (b['odds'] - 1)
                if b['type'] == 'S': wins_s += 1
                else: wins_m += 1
            else:
                bankroll -= stake
                if b['type'] == 'S': losses_s += 1
                else: losses_m += 1

    print("\n--- 💰 DUAL BRAIN RESULTS ---")
    print(f"Spread Win Rate: {(wins_s/(wins_s+losses_s)):.2%}")
    print(f"ML Win Rate:     {(wins_m/(wins_m+losses_m)):.2%}")
    print(f"Final Bankroll:  ${bankroll:.2f}")
    print(f"Total ROI:       {((bankroll-1000)/1000):.2%}")

if __name__ == "__main__":
    audit_dual_clean()
