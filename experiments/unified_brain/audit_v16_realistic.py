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

def audit_v16_realistic():
    print("--- 🏛️ V16 STRESS TEST (NIGHTMARE MODE) ---")
    print("Conditions: 10% Worse Odds, 0.5pt Line Penalty, No Longshots > 3.50")
    
    # 1. Load Data
    data_path = "projects/nba_betting/experiments/unified_brain/data/v16_features_audit_v2.csv"
    model_path = "projects/nba_betting/experiments/unified_brain/v16_full.pkl"
    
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
    
    # STRESS PARAMETERS
    ODDS_PENALTY = 0.90 # We only get 90% of the profit (Heavy Juice)
    SPREAD_PENALTY = 0.5 # Line moves 0.5 pts against us
    MAX_ODDS = 3.50 # No longshots
    
    for date in dates:
        slate = df[df['GAME_DATE'] == date].copy()
        potential_bets = []
        
        for _, row in slate.iterrows():
            pred_margin = row['PRED_MARGIN']
            spread = row['SPREAD_LINE']
            actual_margin = row['TARGET_PM_HOME']
            
            # 1. Spread Logic (With Penalty)
            # If we like Home, we bet Home -0.5 worse.
            # If we like Away, we bet Away -0.5 worse.
            
            # Original Logic
            cover_margin = pred_margin + spread
            
            if abs(cover_margin) > 1.5:
                conf = min(0.5 + (abs(cover_margin)/20.0), 0.75)
                
                # Apply Stress
                stress_spread = spread
                if cover_margin > 0: # Like Home
                    stress_spread = spread - SPREAD_PENALTY # Line moves against Home (e.g. -5 becomes -5.5)
                    # Did Home Cover the WORSE line?
                    win = (actual_margin + stress_spread) > 0
                    potential_bets.append({'type': 'Spread', 'odds': 1.91, 'p': conf, 'win': win})
                else: # Like Away
                    # Line moves against Away. If Spread was +5 (Home), Away is -5. 
                    # If we like Away, we want Spread to be high. 
                    # Penalty: Spread becomes LOWER (e.g. +5 becomes +4.5).
                    stress_spread = spread - SPREAD_PENALTY # Wait. Home Line.
                    # If Spread is -5 (Home Fav). Away is +5.
                    # Penalty: Away becomes +4.5. This means Home Line becomes -4.5? No.
                    # Home Line becomes "More Positive" / "Less Negative".
                    # Let's simplify: 
                    # We need the Actual Result to beat the Spread by an EXTRA 0.5.
                    # Win Condition: (Actual_Margin - Pred_Direction * 0.5) covers Spread.
                    
                    # Correct Implementation:
                    # If betting Home: Actual Margin must be > -Spread + 0.5
                    # If betting Away: Actual Margin must be < -Spread - 0.5
                    
                    if cover_margin > 0: # Bet Home
                         win = (actual_margin + spread) > 0.5
                    else: # Bet Away
                         win = (actual_margin + spread) < -0.5
                         
                    potential_bets.append({'type': 'Spread', 'odds': 1.91, 'p': conf, 'win': win})

            # 2. Moneyline Logic (With Max Odds Cap)
            ml_prob = 1 / (1 + np.exp(-0.15 * pred_margin))
            
            # Home ML
            if row['SYNTHETIC_ML_HOME'] > 1.0 and row['SYNTHETIC_ML_HOME'] <= MAX_ODDS:
                edge = (ml_prob * row['SYNTHETIC_ML_HOME']) - 1
                if edge > 0.05:
                    potential_bets.append({'type': 'ML', 'odds': row['SYNTHETIC_ML_HOME'], 'p': ml_prob, 'win': actual_margin > 0})
            
            # Away ML
            if row['SYNTHETIC_ML_AWAY'] > 1.0 and row['SYNTHETIC_ML_AWAY'] <= MAX_ODDS:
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
        
        scale_factor = 1.0
        if total_f > 0.10: scale_factor = 0.10 / total_f
            
        daily_pnl = 0
        bets_placed = 0
        
        for bet in active_bets:
            stake = bankroll * bet['f'] * scale_factor
            if stake < 1.00: continue
            
            bets_placed += 1
            if bet['win']:
                # PENALTY: Reduce profit by 10%
                raw_profit = stake * (bet['odds'] - 1)
                profit = raw_profit * ODDS_PENALTY
                daily_pnl += profit
                wins += 1
            else:
                daily_pnl -= stake
                losses += 1
        
        bankroll += daily_pnl
        total_bets += bets_placed

    print("\n--- 📉 STRESS TEST RESULTS ---")
    print(f"Total Bets: {total_bets}")
    print(f"Win Rate:   {(wins/(wins+losses) if wins+losses>0 else 0):.2%}")
    print(f"Final Bankroll: ${bankroll:.2f} (Start $1000)")
    print(f"ROI: {((bankroll-1000)/1000):.2%}")

if __name__ == "__main__":
    audit_v16_realistic()
