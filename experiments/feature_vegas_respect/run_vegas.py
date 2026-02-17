import pandas as pd
import numpy as np
import os
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

def run_vegas_feature():
    print("--- 🎰 EXPERIMENT: VEGAS RESPECT FEATURE ---")
    
    # 1. Load Feature Store V2
    path = "projects/nba_betting/experiments/unified_brain/data/v16_features_train_v2.csv"
    if not os.path.exists(path): return
    
    df = pd.read_csv(path)
    df = df.sort_values('GAME_DATE').reset_index(drop=True)
    
    # 2. Engineer New Feature: Rolling Cover Margin
    # We need to calculate this from raw columns if not present.
    # Current columns: HOME_R_PLUS_MINUS, etc.
    # We assume 'PLUS_MINUS' is relative to Opponent.
    # Cover Margin = PLUS_MINUS + SPREAD.
    # We need the *Rolling* version of this.
    # Since our Feature Store already aggregated "Rolling PM", we don't have game-by-game history here easily.
    # We would need to rebuild the feature store to add this.
    
    # SHORTCUT for Prototype:
    # Use 'HOME_R_PLUS_MINUS' vs 'SPREAD_LINE'.
    # If a team has a High Rolling PM (+10) but the Spread is only -2, the market "Disrespects" them.
    # Feature: RESIDUAL = HOME_R_PLUS_MINUS - (SPREAD_LINE * -1)
    # Logic: If Team is +10 avg, Spread should be -10. 
    # If Spread is -2, Residual is +8. (Market thinks their +10 is fake).
    
    df['VEGAS_RESIDUAL'] = df['HOME_R_PLUS_MINUS'] - (df['SPREAD_LINE'] * -1)
    
    # 3. Train
    # Baseline Features
    base_feats = [c for c in df.columns if 'TARGET' not in c and 'GAME' not in c and 'SYNTHETIC' not in c and 'VEGAS' not in c]
    exp_feats = base_feats + ['VEGAS_RESIDUAL']
    
    target = 'TARGET_PM_HOME'
    
    # Split
    split = int(len(df)*0.85)
    train = df.iloc[:split]
    val = df.iloc[split:]
    
    # A. Baseline Training (Control)
    scaler = StandardScaler()
    X_train_b = scaler.fit_transform(train[base_feats])
    X_val_b = scaler.transform(val[base_feats])
    
    model_b = MLPRegressor(hidden_layer_sizes=(64,32), random_state=42, max_iter=500)
    model_b.fit(X_train_b, train[target])
    preds_b = model_b.predict(X_val_b)
    acc_b = accuracy_score((val[target] + val['SPREAD_LINE']) > 0, (preds_b + val['SPREAD_LINE']) > 0)
    
    # B. Experiment Training (Test)
    scaler_e = StandardScaler()
    X_train_e = scaler_e.fit_transform(train[exp_feats])
    X_val_e = scaler_e.transform(val[exp_feats])
    
    model_e = MLPRegressor(hidden_layer_sizes=(64,32), random_state=42, max_iter=500)
    model_e.fit(X_train_e, train[target])
    preds_e = model_e.predict(X_val_e)
    acc_e = accuracy_score((val[target] + val['SPREAD_LINE']) > 0, (preds_e + val['SPREAD_LINE']) > 0)
    
    print(f"\n[Results]")
    print(f"Baseline Accuracy: {acc_b:.2%}")
    print(f"Vegas Respect Acc: {acc_e:.2%}")
    print(f"Impact: {acc_e - acc_b:+.2%}")
    
    # Save Report
    with open("projects/nba_betting/experiments/feature_vegas_respect/REPORT.md", "a") as f:
        f.write(f"\n## 📊 Results\n")
        f.write(f"*   **Baseline:** {acc_b:.2%}\n")
        f.write(f"*   **New Feature:** {acc_e:.2%}\n")
        f.write(f"*   **Delta:** {acc_e - acc_b:+.2%}\n")

if __name__ == "__main__":
    run_vegas_feature()
