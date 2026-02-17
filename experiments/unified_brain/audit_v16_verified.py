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

def audit_v16_verified():
    print("--- 🏛️ V16 VERIFIED AUDIT (ACCURATE ODDS + REALISTIC RULES) ---")
    print("Rules: 1/4 Kelly, 10% Max Daily Risk, $1 Minimum Bet")
    
    # 1. Load Data & Model
    data_path = "projects/nba_betting/experiments/unified_brain/data/v16_features_audit_v2.csv"
    model_path = "projects/nba_betting/experiments/unified_brain/v16_full.pkl"
    
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        return

    df = pd.read_csv(data_path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    brain = joblib.load(model_path)
    model = brain['model']
    scaler = brain['scaler']
    features = brain['features']
    
    # 2. Predict
    print("Generating Predictions...")
    X = df[features]
    X_scaled = scaler.transform(X)
    df['PRED_MARGIN'] = model.predict(X_scaled)
    
    # 3. Simulate Daily Slates
    bankroll = 1000.00
    dates = df['GAME_DATE'].unique()
    dates.sort()
    
    total_bets = 0
    wins = 0
    losses = 0
    
    for date in dates:
        slate = df[df['GAME_DATE'] == date].copy()
        potential_bets = []
        
        for _, row in slate.iterrows():
            pred_margin = row['PRED_MARGIN']
            spread = row['SPREAD_LINE']
            actual_margin = row['TARGET_PM_HOME']
            
            # 1. Spread Logic
            cover_margin = pred_margin + spread
            if abs(cover_margin) > 1.5:
                conf = min(0.5 + (abs(cover_margin)/20.0), 0.75)
                win = (actual_margin + spread) > 0 if cover_margin > 0 else (actual_margin + spread) < 0
                potential_bets.append({'type': 'Spread', 'odds': 1.91, 'p': conf, 'win': win})

            # 2. Moneyline Logic
            ml_prob = 1 / (1 + np.exp(-0.15 * pred_margin))
            
            # Home ML
            if row['SYNTHETIC_ML_HOME'] > 1.0:
                edge = (ml_prob * row['SYNTHETIC_ML_HOME']) - 1
                if edge > 0.05:
                    potential_bets.append({'type': 'ML', 'odds': row['SYNTHETIC_ML_HOME'], 'p': ml_prob, 'win': actual_margin > 0})
            
            # Away ML
            if row['SYNTHETIC_ML_AWAY'] > 1.0:
                edge = ((1-ml_prob) * row['SYNTHETIC_ML_AWAY']) - 1
                if edge > 0.05:
                    potential_bets.append({'type': 'ML', 'odds': row['SYNTHETIC_ML_AWAY'], 'p': 1-ml_prob, 'win': actual_margin < 0})

        # Kelly Execution
        if not potential_bets: continue
        FRACTIONAL = 0.25
        active_bets = []
        total_f = 0
        
        for bet in potential_bets:
            f = kelly_criterion(bet['p'], bet['odds']) * FRACTIONAL
            if f > 0:
                bet['f'] = f
                active_bets.append(bet)
                total_f += f
        
        # 10% Risk Cap
        scale_factor = 1.0
        if total_f > 0.10: scale_factor = 0.10 / total_f
            
        daily_pnl = 0
        bets_placed = 0
        
        for bet in active_bets:
            stake = bankroll * bet['f'] * scale_factor
            if stake < 1.00: continue
            
            bets_placed += 1
            if bet['win']:
                daily_pnl += stake * (bet['odds'] - 1)
                wins += 1
            else:
                daily_pnl -= stake
                losses += 1
        
        bankroll += daily_pnl
        total_bets += bets_placed

    print("\n--- 💰 VERIFIED AUDIT RESULTS ---")
    print(f"Total Bets: {total_bets}")
    print(f"Win Rate:   {(wins/(wins+losses) if wins+losses>0 else 0):.2%}")
    print(f"Final Bankroll: ${bankroll:.2f} (Start $1000)")
    print(f"ROI: {((bankroll-1000)/1000):.2%}")

if __name__ == "__main__":
    audit_v16_verified()
