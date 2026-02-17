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

def audit_v17_plus():
    print("\n--- 🏛️ V17+ MINI-SERIES AUDIT (2023-24) ---")
    
    model_path = "projects/nba_betting/experiments/v17_specialist_integration/v17_plus_brain.pkl"
    audit_path = "projects/nba_betting/experiments/v17_specialist_integration/data/audit_v4.csv"
    
    m = joblib.load(model_path)
    model, scaler, features = m['model'], m['scaler'], m['features']
    
    df = pd.read_csv(audit_path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    
    print("Simulating Season...")
    X_scaled = scaler.transform(df[features])
    df['PRED'] = model.predict(X_scaled)
    
    bankroll = 1000.00
    dates = df['GAME_DATE'].unique()
    dates.sort()
    
    wins = 0
    losses = 0
    
    for date in dates:
        slate = df[df['GAME_DATE'] == date]
        potential = []
        for _, row in slate.iterrows():
            # Spread
            cover_margin = row['PRED'] + row['SPREAD_LINE']
            if abs(cover_margin) > 1.5:
                p = min(0.5 + (abs(cover_margin)/20.0), 0.75)
                f = kelly_criterion(p, 1.91) * 0.25
                win = (row['TARGET_PM'] + row['SPREAD_LINE']) > 0 if cover_margin > 0 else (row['TARGET_PM'] + row['SPREAD_LINE']) < 0
                if f > 0: potential.append({'odds': 1.91, 'f': f, 'win': win})
            
            # ML
            p_ml = 1 / (1 + np.exp(-0.15 * row['PRED']))
            
            # FOOL'S GOLD FILTER: >10% gap on underdogs often loses
            implied_h = 1 / row['SYN_ML_H']
            implied_a = 1 / row['SYN_ML_A']
            
            # Home
            f_h = kelly_criterion(p_ml, row['SYN_ML_H']) * 0.25
            # if row['SPREAD_LINE'] > 3.0 and (p_ml - implied_h) > 0.10: f_h = 0 # Kill Fool's Gold
            if f_h > 0: potential.append({'odds': row['SYN_ML_H'], 'f': f_h, 'win': row['TARGET_PM'] > 0})
            
            # Away
            f_a = kelly_criterion(1-p_ml, row['SYN_ML_A']) * 0.25
            # if row['SPREAD_LINE'] < -3.0 and ((1-p_ml) - implied_a) > 0.10: f_a = 0 # Kill Fool's Gold
            if f_a > 0: potential.append({'odds': row['SYN_ML_A'], 'f': f_a, 'win': row['TARGET_PM'] < 0})

        if not potential: continue
        total_f = sum(b['f'] for b in potential)
        scale = 0.10 / total_f if total_f > 0.10 else 1.0
        
        for b in potential:
            stake = bankroll * b['f'] * scale
            if stake < 1.00: continue
            if b['win']:
                bankroll += stake * (b['odds'] - 1)
                wins += 1
            else:
                bankroll -= stake
                losses += 1

    print(f"\n--- 💰 V17+ VERIFIED RESULTS ---")
    print(f"Final Bankroll: ${bankroll:.2f}")
    print(f"Total ROI:     {((bankroll-1000)/1000):.2%}")
    print(f"Win Rate:      {(wins/(wins+losses)):.2%}")

if __name__ == "__main__":
    audit_v17_plus()
