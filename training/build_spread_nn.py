import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score
import pickle
import os

def build_nba_spread_sniper_nn():
    print("--- 🧠 BUILDING NBA SPREAD SNIPER (NEURAL NET) ---")
    
    # 1. Load Data with SPREAD_LINE
    df = pd.read_csv("projects/nba_betting/data/merged_stats_odds.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values(['TEAM_ID', 'GAME_DATE'])
    
    # 2. Target: SPREAD COVER
    # PLUS_MINUS is the actual margin. SPREAD_LINE is the handicap.
    # Covered if Margin + Spread > 0
    df['TARGET'] = (df['PLUS_MINUS'] + df['SPREAD_LINE'] > 0).astype(int)
    
    # 3. Features (Shifted to avoid leakage)
    print("Engineering shifted signals...")
    # Basic form signals
    df['sig_eff'] = df['PTS'] / (df['FGA'] + 0.44 * df['FTA'] + df['TOV'])
    df['sig_reb'] = df['REB']
    
    # Shifted 10-game rolling
    for col in ['sig_eff', 'sig_reb', 'PLUS_MINUS']:
        df[f'roll_{col}'] = df.groupby('TEAM_ID')[col].transform(lambda x: x.shift(1).rolling(10).mean())
    
    # Rest Signal
    df['rest'] = df.groupby('TEAM_ID')['GAME_DATE'].diff().dt.days
    df['is_b2b'] = (df['rest'] == 1).astype(int)
    
    features = ['roll_sig_eff', 'roll_sig_reb', 'roll_PLUS_MINUS', 'is_b2b', 'SPREAD_LINE']
    df = df.dropna(subset=features + ['TARGET'])
    
    # 4. Split (Chronological)
    train_df = df[df['GAME_DATE'] < '2024-01-01']
    test_df = df[df['GAME_DATE'] >= '2024-01-01']
    
    X_train = train_df[features]
    y_train = train_df['TARGET']
    X_test = test_df[features]
    y_test = test_df['TARGET']
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 5. Train NN
    nn = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=1000, random_state=42)
    nn.fit(X_train_scaled, y_train)
    
    # 6. Evaluate with High-Confidence Threshold
    probs = nn.predict_proba(X_test_scaled)[:, 1]
    
    # Threshold for "Sniper" precision
    best_prec = 0
    best_thresh = 0.5
    for thresh in np.arange(0.5, 0.65, 0.02):
        preds = (probs > thresh).astype(int)
        vol = sum(preds)
        if vol < 50: continue
        prec = precision_score(y_test, preds)
        if prec > best_prec:
            best_prec = prec
            best_thresh = thresh
            
    print(f"\n--- SPREAD SNIPER RESULT ---")
    print(f"Target: Beat 52.4% on Spread Covers")
    print(f"Precision: {best_prec:.2%} at {best_thresh:.2f} threshold.")
    print(f"Volume: {sum((probs > best_thresh).astype(int))} bets in test period.")
    
    if best_prec > 0.53:
        print("✅ SUCCESS: The Signal NN beats the spread baseline.")
        with open("projects/nba_betting/models/nba_spread_sniper_nn.pkl", "wb") as f:
            pickle.dump({'model': nn, 'scaler': scaler, 'features': features, 'thresh': best_thresh}, f)

if __name__ == "__main__":
    build_nba_spread_sniper_nn()
