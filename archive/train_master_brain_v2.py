import pandas as pd
import numpy as np
import pickle
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score

def train_specialist_brain_v2():
    print("--- 🧠 TRAINING NBA SPECIALIST BRAIN V2 ---")
    
    # 1. Load Data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    
    # 2. Extract Specialized Signals
    # Signal A: B2B/Rest
    h = df[['GAME_DATE_home', 'TEAM_ID_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    flat['rest'] = flat.groupby('id')['date'].diff().dt.days
    flat['is_b2b'] = (flat['rest'] == 1).astype(int)
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    
    df = df.merge(flat[['date_str', 'id', 'is_b2b']], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'is_b2b': 'h_b2b'})
    df = df.merge(flat[['date_str', 'id', 'is_b2b']], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'is_b2b': 'a_b2b'})
    
    # Signal B: Efficiency Proxy
    df['h_eff'] = df['PTS_home'] / df['FGA_home']
    df['a_eff'] = df['PTS_away'] / df['FGA_away']
    
    # Signal C: Rebounding Proxy
    df['reb_diff'] = df['REB_home'] - df['REB_away']
    
    # Signal D: Turnover Proxy
    df['tov_diff'] = df['TOV_home'] - df['TOV_away']
    
    # 3. Target: Home Win (Moneyline)
    df['TARGET'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    
    features = ['h_b2b', 'a_b2b', 'h_eff', 'a_eff', 'reb_diff', 'tov_diff']
    df = df.dropna(subset=features)
    
    # 4. Train the Neural Net (Deep Stacking)
    X = df[features]
    y = df['TARGET']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Deeper architecture for specialist interactions
    nn = MLPClassifier(hidden_layer_sizes=(32, 16, 8), max_iter=1000, random_state=42)
    nn.fit(X_scaled, y)
    
    # 5. Save the Brain
    with open("projects/nba_betting/models/nba_master_brain_v2.pkl", "wb") as f:
        pickle.dump({'model': nn, 'scaler': scaler, 'features': features}, f)
    
    print(f"✅ Master Brain V2 trained on {len(df)} games using {len(features)} specialist signals.")

if __name__ == "__main__":
    train_specialist_brain_v2()
