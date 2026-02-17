import pandas as pd
import numpy as np
import joblib
import os

def audit_v16_roi():
    print("--- 🏛️ PROJECT MANHATTAN: V16 FINANCIAL AUDIT (2023-2024) ---")
    
    # 1. Load Data & Model
    data_path = "projects/nba_betting/experiments/unified_brain/data/v16_features_audit_v2.csv"
    model_path = "projects/nba_betting/experiments/unified_brain/v16_full.pkl"
    
    if not os.path.exists(data_path) or not os.path.exists(model_path):
        print("❌ Error: Audit data or Model not found.")
        return

    df = pd.read_csv(data_path)
    brain = joblib.load(model_path)
    
    model = brain['model']
    scaler = brain['scaler']
    features = brain['features']
    
    print(f"Auditing {len(df)} games from The Vault (2023-2024)...")
    
    # 2. Predict
    X = df[features]
    X_scaled = scaler.transform(X)
    pred_margins = model.predict(X_scaled)
    
    # DEBUG STATS
    print(f"Pred Margins: Mean={np.mean(pred_margins):.2f}, Max={np.max(pred_margins):.2f}, Min={np.min(pred_margins):.2f}")
    
    # 3. Simulate Betting
    bankroll = 1000.00
    current_bankroll = bankroll
    
    wins_spread = 0
    losses_spread = 0
    wins_ml = 0
    losses_ml = 0
    
    for i, row in df.iterrows():
        try:
            pred_margin = pred_margins[i]
            actual_margin = row['TARGET_PM_HOME']
            spread = row['SPREAD_LINE']
            syn_ml_home = row['SYNTHETIC_ML_HOME']
            syn_ml_away = row['SYNTHETIC_ML_AWAY']
        except KeyError:
            continue 
            
        # --- 1. SPREAD STRATEGY ---
        predicted_cover_margin = pred_margin + spread
        min_edge_spread = 1.5
        
        if abs(predicted_cover_margin) > min_edge_spread:
            stake = 20.0 # Flat $20 bet
            if predicted_cover_margin > 0: # Bet Home Spread
                # Home Cover: Margin + Spread > 0
                if (actual_margin + spread) > 0:
                    current_bankroll += stake * 0.91
                    wins_spread += 1
                elif (actual_margin + spread) < 0:
                    current_bankroll -= stake
                    losses_spread += 1
            else: # Bet Away Spread
                if (actual_margin + spread) < 0:
                    current_bankroll += stake * 0.91
                    wins_spread += 1
                elif (actual_margin + spread) > 0:
                    current_bankroll -= stake
                    losses_spread += 1

        # --- 2. MONEYLINE STRATEGY ---
        # Logistic Prob
        implied_prob_home = 1 / (1 + np.exp(-0.15 * pred_margin))
        
        # Check Home
        if syn_ml_home > 1.0:
            edge_home = (implied_prob_home * syn_ml_home) - 1
            if edge_home > 0.05: 
                stake = 20.0
                if actual_margin > 0:
                    current_bankroll += stake * (syn_ml_home - 1)
                    wins_ml += 1
                else:
                    current_bankroll -= stake
                    losses_ml += 1
                
        # Check Away
        if syn_ml_away > 1.0:
            edge_away = ((1 - implied_prob_home) * syn_ml_away) - 1
            if edge_away > 0.05:
                stake = 20.0
                if actual_margin < 0:
                    current_bankroll += stake * (syn_ml_away - 1)
                    wins_ml += 1
                else:
                    current_bankroll -= stake
                    losses_ml += 1

    # 4. Reporting
    total_spread = wins_spread + losses_spread
    total_ml = wins_ml + losses_ml
    
    roi = (current_bankroll - bankroll) / bankroll
    
    print("\n--- 💰 V16 DETAILED AUDIT (2023-2024) ---")
    print(f"Spread Bets:   {total_spread}")
    print(f"Spread Win %:  {(wins_spread/total_spread if total_spread else 0):.2%}")
    print(f"ML Bets:       {total_ml}")
    print(f"ML Win %:      {(wins_ml/total_ml if total_ml else 0):.2%}")
    print(f"Total ROI:     {roi:+.2%}")
    print(f"End Bankroll:  ${current_bankroll:.2f}")

if __name__ == "__main__":
    audit_v16_roi()
