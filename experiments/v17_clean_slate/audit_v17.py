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

def audit_v17():
    print("\n--- 🏛️ V17 CLEAN SLATE AUDIT (THE VAULT) ---")
    
    # 1. Load Model & Data
    model_path = "projects/nba_betting/experiments/v17_clean_slate/v17_brain.pkl"
    audit_path = "projects/nba_betting/THE_VAULT_LOCKED/v16_features_audit_v2.csv"
    
    if not os.path.exists(model_path):
        print("Error: Model not found. Training still in progress?")
        return

    m = joblib.load(model_path)
    model, scaler, features = m['model'], m['scaler'], m['features']
    
    df = pd.read_csv(audit_path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    
    # 2. Predict
    print(f"Running predictions on {len(df)} games from The Vault...")
    X_scaled = scaler.transform(df[features])
    df['PRED_MARGIN'] = model.predict(X_scaled)
    
    # 3. Simulate Daily Betting
    bankroll = 1000.00
    dates = df['GAME_DATE'].unique()
    dates.sort()
    
    wins = 0
    losses = 0
    
    for date in dates:
        slate = df[df['GAME_DATE'] == date]
        potential_bets = []
        
        for _, row in slate.iterrows():
            pred = row['PRED_MARGIN']
            spread = row['SPREAD_LINE']
            actual = row['TARGET_PM_HOME']
            
            # Spread Bet
            cover_margin = pred + spread
            if abs(cover_margin) > 1.5:
                p = min(0.5 + (abs(cover_margin)/20.0), 0.75)
                f = kelly_criterion(p, 1.91) * 0.25
                win = (actual + spread) > 0 if cover_margin > 0 else (actual + spread) < 0
                if f > 0: potential_bets.append({'odds': 1.91, 'f': f, 'win': win})
            
            # ML Bet
            p_ml = 1 / (1 + np.exp(-0.15 * pred))
            # Home
            f_h = kelly_criterion(p_ml, row['SYNTHETIC_ML_HOME']) * 0.25
            if f_h > 0: potential_bets.append({'odds': row['SYNTHETIC_ML_HOME'], 'f': f_h, 'win': actual > 0})
            # Away
            f_a = kelly_criterion(1-p_ml, row['SYNTHETIC_ML_AWAY']) * 0.25
            if f_a > 0: potential_bets.append({'odds': row['SYNTHETIC_ML_AWAY'], 'f': f_a, 'win': actual < 0})

        if not potential_bets: continue
        
        # Risk Cap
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

    print("\n--- 💰 V17 VERIFIED RESULTS ---")
    print(f"Final Bankroll: ${bankroll:.2f}")
    print(f"Total ROI:     {((bankroll-1000)/1000):.2%}")
    print(f"Win Rate:      {(wins/(wins+losses)):.2%}")

if __name__ == "__main__":
    audit_v17()
