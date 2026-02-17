import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score
import pickle
import os

def build_signal_orchestrator_nn():
    print("--- 🧠 BUILDING NBA SIGNAL ORCHESTRATOR (NEURAL NET) ---")
    
    # 1. Load the Historical Dual-Sided Data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    
    # 2. Re-engineer the Core Signals
    # SIGNAL A: B2B Punisher Logic
    h = df[['GAME_DATE_home', 'TEAM_ID_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id'})
    flat = pd.concat([h, a])
    flat['date'] = pd.to_datetime(flat['date'])
    flat = flat.sort_values(['id', 'date'])
    flat['rest'] = flat.groupby('id')['date'].diff().dt.days
    flat['is_b2b'] = (flat['rest'] == 1).astype(int)
    
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    df = df.merge(flat[['date_str', 'id', 'is_b2b']], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'is_b2b': 'sig_b2b_h'})
    df = df.merge(flat[['date_str', 'id', 'is_b2b']], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'is_b2b': 'sig_b2b_a'})
    
    # SIGNAL B: Rebound Dominance (Reb Diff)
    df['sig_reb_diff'] = df['REB_home'] - df['REB_away']
    
    # SIGNAL C: Efficiency Gap (Points per FGA)
    df['sig_eff_h'] = df['PTS_home'] / df['FGA_home']
    df['sig_eff_a'] = df['PTS_away'] / df['FGA_away']
    df['sig_eff_diff'] = df['sig_eff_h'] - df['sig_eff_a']
    
    # TARGET: Home Win (since historical spread data isn't in this CSV yet)
    df['TARGET'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    
    signal_features = ['sig_b2b_h', 'sig_b2b_a', 'sig_reb_diff', 'sig_eff_diff']
    df = df.dropna(subset=signal_features)
    
    # 3. Train/Test Split
    train_df = df.iloc[:-1000] # Leave last 1000 for test
    test_df = df.iloc[-1000:]
    
    X_train = train_df[signal_features]
    y_train = train_df['TARGET']
    X_test = test_df[signal_features]
    y_test = test_df['TARGET']
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 4. Neural Net Orchestrator
    # Architecture: Input (4 signals) -> Hidden (8) -> Hidden (4) -> Output (Win Prob)
    nn = MLPClassifier(hidden_layer_sizes=(8, 4), activation='relu', solver='adam', max_iter=1000, random_state=42)
    nn.fit(X_train_scaled, y_train)
    
    # 5. Evaluate
    probs = nn.predict_proba(X_test_scaled)[:, 1]
    # Test a high-confidence threshold
    preds = (probs > 0.60).astype(int)
    
    vol = sum(preds)
    if vol > 0:
        prec = precision_score(y_test, preds)
        print(f"\n--- SIGNAL ORCHESTRATOR RESULT ---")
        print(f"Signals Combined: {len(signal_features)}")
        print(f"Precision at 60% confidence: {prec:.2%}")
        print(f"Volume: {vol} bets out of {len(test_df)} games.")
        
        if prec > 0.55:
            print("✅ SUCCESS: The Neural Net is effectively weighting the signals.")
            with open("projects/nba_betting/models/nba_signal_nn.pkl", "wb") as f:
                pickle.dump({'model': nn, 'scaler': scaler, 'features': signal_features}, f)

if __name__ == "__main__":
    build_signal_orchestrator_nn()
