import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score
import pickle
import os

def build_signal_orchestrator_nn_honest():
    print("--- 🧠 BUILDING NBA SIGNAL ORCHESTRATOR (HONEST NN) ---")
    
    # 1. Load Data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    
    # 2. Honest Feature Engineering (SHIFT PROTOCOL)
    # We must use stats from BEFORE the game to predict the outcome.
    
    # Flatten to calculate rolling stats per team
    h = df[['GAME_DATE_home', 'TEAM_ID_home', 'PTS_home', 'REB_home', 'FGA_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id', 'PTS_home': 'pts', 'REB_home': 'reb', 'FGA_home': 'fga'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away', 'PTS_away', 'REB_away', 'FGA_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'PTS_away': 'pts', 'REB_away': 'reb', 'FGA_away': 'fga'})
    flat = pd.concat([h, a])
    flat['date'] = pd.to_datetime(flat['date'])
    flat = flat.sort_values(['id', 'date'])
    
    # Calculate Rolling 10-game stats (Shifted by 1 to avoid leakage)
    print("Calculating honest rolling signals...")
    flat['roll_pts'] = flat.groupby('id')['pts'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['roll_reb'] = flat.groupby('id')['reb'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['roll_fga'] = flat.groupby('id')['fga'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['rest'] = flat.groupby('id')['date'].diff().dt.days
    flat['is_b2b'] = (flat['rest'] == 1).astype(int)
    
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    
    # Map back to game rows
    # Home stats
    df = df.merge(flat[['date_str', 'id', 'is_b2b', 'roll_pts', 'roll_reb', 'roll_fga']], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'is_b2b': 'sig_b2b_h', 'roll_pts': 'h_pts', 'roll_reb': 'h_reb', 'roll_fga': 'h_fga'})
    # Away stats
    df = df.merge(flat[['date_str', 'id', 'is_b2b', 'roll_pts', 'roll_reb', 'roll_fga']], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'is_b2b': 'sig_b2b_a', 'roll_pts': 'a_pts', 'roll_reb': 'a_reb', 'roll_fga': 'a_fga'})
    
    # Combined Signals
    df['sig_reb_diff'] = df['h_reb'] - df['a_reb']
    df['sig_pts_diff'] = df['h_pts'] - df['a_pts']
    
    df['TARGET'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    
    features = ['sig_b2b_h', 'sig_b2b_a', 'sig_reb_diff', 'sig_pts_diff']
    df = df.dropna(subset=features)
    
    # 3. Split
    train_df = df.iloc[:-1000]
    test_df = df.iloc[-1000:]
    
    X_train = train_df[features]
    y_train = train_df['TARGET']
    X_test = test_df[features]
    y_test = test_df['TARGET']
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 4. Train NN
    nn = MLPClassifier(hidden_layer_sizes=(8, 4), max_iter=1000, random_state=42)
    nn.fit(X_train_scaled, y_train)
    
    # 5. Evaluate
    probs = nn.predict_proba(X_test_scaled)[:, 1]
    preds = (probs > 0.55).astype(int)
    
    vol = sum(preds)
    if vol > 0:
        prec = precision_score(y_test, preds)
        print(f"\n--- HONEST SIGNAL ORCHESTRATOR ---")
        print(f"Precision: {prec:.2%}")
        print(f"Volume: {vol}/1000 games")
        
        if prec > 0.524:
            print("✅ SUCCESS: The NN found a profitable edge using honest signals.")
            with open("projects/nba_betting/models/nba_signal_nn_v2.pkl", "wb") as f:
                pickle.dump({'model': nn, 'scaler': scaler}, f)

if __name__ == "__main__":
    build_signal_orchestrator_nn_honest()
