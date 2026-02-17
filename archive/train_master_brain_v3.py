import pandas as pd
import numpy as np
import pickle
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

def train_master_brain_v3():
    print("--- 🧠 TRAINING NBA MASTER BRAIN V3 (BOUNCE-BACK EDITION) ---")
    
    # 1. Load Data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    
    # 2. Advanced Feature Engineering
    # A: B2B / Rest
    h = df[['GAME_DATE_home', 'TEAM_ID_home', 'PLUS_MINUS_home', 'PTS_home', 'FGA_home', 'REB_home', 'TOV_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id', 'PLUS_MINUS_home': 'pm', 'PTS_home': 'pts', 'FGA_home': 'fga', 'REB_home': 'reb', 'TOV_home': 'tov'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away', 'PLUS_MINUS_away', 'PTS_away', 'FGA_away', 'REB_away', 'TOV_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'PLUS_MINUS_away': 'pm', 'PTS_away': 'pts', 'FGA_away': 'fga', 'REB_away': 'reb', 'TOV_away': 'tov'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    
    # Pre-Tipoff Signals
    print("Generating specialist signals...")
    flat['prev_pm'] = flat.groupby('id')['pm'].shift(1)
    flat['r_eff'] = flat.groupby('id')['pts'].transform(lambda x: x.shift(1).rolling(10).mean()) / flat.groupby('id')['fga'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['r_reb'] = flat.groupby('id')['reb'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['r_tov'] = flat.groupby('id')['tov'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['is_b2b'] = (flat.groupby('id')['date'].diff().dt.days == 1).astype(int)
    
    # EXPERIMENT #1: Humiliation Signal
    flat['sig_hum'] = (flat['prev_pm'] < -20).astype(int)
    
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    
    # Merge back
    df = df.merge(flat[['date_str', 'id', 'is_b2b', 'r_eff', 'r_reb', 'r_tov', 'sig_hum']], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'is_b2b': 'h_b2b', 'r_eff': 'h_eff', 'r_reb': 'h_reb', 'r_tov': 'h_tov', 'sig_hum': 'h_hum'})
    df = df.merge(flat[['date_str', 'id', 'is_b2b', 'r_eff', 'r_reb', 'r_tov', 'sig_hum']], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'is_b2b': 'a_b2b', 'r_eff': 'a_eff', 'r_reb': 'a_reb', 'r_tov': 'a_tov', 'sig_hum': 'a_hum'})
    
    # 3. Target
    df['TARGET'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    
    features = ['h_b2b', 'a_b2b', 'h_eff', 'a_eff', 'h_reb', 'a_reb', 'h_tov', 'a_tov', 'h_hum', 'a_hum']
    df = df.dropna(subset=features)
    
    # 4. Train
    scaler = StandardScaler()
    X = scaler.fit_transform(df[features])
    y = df['TARGET']
    
    nn = MLPClassifier(hidden_layer_sizes=(64, 32, 16), max_iter=1000, random_state=42)
    nn.fit(X, y)
    
    # 5. Save
    with open("projects/nba_betting/models/nba_master_brain_v3.pkl", "wb") as f:
        pickle.dump({'model': nn, 'scaler': scaler, 'features': features}, f)
    
    print(f"✅ Master Brain V3 trained on {len(df)} games using 10 specialist signals.")

if __name__ == "__main__":
    train_master_brain_v3()
