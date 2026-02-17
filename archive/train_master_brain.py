import pandas as pd
import numpy as np
import pickle
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score

def train_specialist_brain():
    print("--- 🧠 TRAINING NBA SPECIALIST BRAIN (THE CONNECTIVE TISSUE) ---")
    
    # 1. Load Data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    
    # 2. Extract Specialized Signals (The Inputs)
    # Specialist A: B2B/Rest Signal
    h = df[['GAME_DATE_home', 'TEAM_ID_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    flat['rest'] = flat.groupby('id')['date'].diff().dt.days
    flat['is_b2b'] = (flat['rest'] == 1).astype(int)
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    
    df = df.merge(flat[['date_str', 'id', 'is_b2b']], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'is_b2b': 'h_b2b'})
    df = df.merge(flat[['date_str', 'id', 'is_b2b']], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'is_b2b': 'a_b2b'})
    
    # Specialist B: Efficiency/Blowout Signal (Rolling 5-game Margin)
    # We'll use the dual-sided rolling stats if available, or calculate them here.
    # For now, let's use the 'PLUS_MINUS_home' as a proxy for team strength.
    df['h_strength'] = df.groupby('TEAM_ID_home')['PLUS_MINUS_home'].transform(lambda x: x.shift(1).rolling(5).mean())
    df['a_strength'] = df.groupby('TEAM_ID_away')['PLUS_MINUS_home'].transform(lambda x: -x.shift(1).rolling(5).mean())
    
    # Specialist C: Closer Proxy (FT% Difference)
    df['sig_ft_diff'] = df['FT_PCT_home'] - df['FT_PCT_away']
    
    # Specialist D: Totals Over/Under Signal
    # High projected total vs line proxy
    df['sig_total_edge'] = (df['PTS_home'] + df['PTS_away']) - 225 # Line proxy
    
    # 3. Target: Home Win (Moneyline)
    df['TARGET'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    
    features = ['h_b2b', 'a_b2b', 'h_strength', 'a_strength', 'sig_ft_diff', 'sig_total_edge']
    df = df.dropna(subset=features)
    
    # 4. Train the Neural Net (Connective Tissue)
    X = df[features]
    y = df['TARGET']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Shallow but wide NN to find patterns in specialist interactions
    nn = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=1000, random_state=42)
    nn.fit(X_scaled, y)
    
    # 5. Save the Brain
    with open("projects/nba_betting/models/nba_master_brain.pkl", "wb") as f:
        pickle.dump({'model': nn, 'scaler': scaler, 'features': features}, f)
    
    print(f"✅ Master Brain trained on {len(df)} games using 5 specialist signals.")

if __name__ == "__main__":
    train_specialist_brain()
