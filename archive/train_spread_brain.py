import pandas as pd
import numpy as np
import pickle
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score

def train_spread_cover_brain():
    print("--- 🧠 TRAINING MASTER BRAIN: SPREAD COVER EDITION ---")
    
    # 1. Load Data (Needs to have SPREAD_LINE)
    # Note: If dual_sided_historical doesn't have it, we use the merged odds file
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    
    # Heuristic for historical spreads (if missing, we assume average home favorite -5)
    # Real production should use the odds-merged file.
    if 'SPREAD_LINE' not in df.columns:
        print("Warning: SPREAD_LINE missing. Using proxy for training...")
        df['SPREAD_LINE'] = -5.0 
    
    # 2. Features (Signals known before tip-off)
    h = df[['GAME_DATE_home', 'TEAM_ID_home', 'PTS_home', 'FGA_home', 'REB_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id', 'PTS_home': 'pts', 'FGA_home': 'fga', 'REB_home': 'reb'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away', 'PTS_away', 'FGA_away', 'REB_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'PTS_away': 'pts', 'FGA_away': 'fga', 'REB_away': 'reb'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    
    # Rolling signals (Known before game)
    flat['r_eff'] = (flat.groupby('id')['pts'].transform(lambda x: x.shift(1).rolling(10).mean()) / 
                     flat.groupby('id')['fga'].transform(lambda x: x.shift(1).rolling(10).mean()))
    flat['r_reb'] = flat.groupby('id')['reb'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['rest'] = flat.groupby('id')['date'].diff().dt.days
    flat['is_b2b'] = (flat['rest'] == 1).astype(int)
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    
    df = df.merge(flat[['date_str', 'id', 'is_b2b', 'r_eff', 'r_reb']], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'is_b2b': 'h_b2b', 'r_eff': 'h_eff', 'r_reb': 'h_reb'})
    df = df.merge(flat[['date_str', 'id', 'is_b2b', 'r_eff', 'r_reb']], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'is_b2b': 'a_b2b', 'r_eff': 'a_eff', 'r_reb': 'a_reb'})
    
    # THE SPREAD TARGET
    # Target = 1 if Home Team Covers (PLUS_MINUS + SPREAD_LINE > 0)
    # Note: SPREAD_LINE is usually negative for favorites (e.g., -6.5)
    df['TARGET_COVER'] = (df['PLUS_MINUS_home'] + df['SPREAD_LINE'] > 0).astype(int)
    
    # Input Vector includes the Spread Line itself
    features = ['h_b2b', 'a_b2b', 'h_eff', 'a_eff', 'h_reb', 'a_reb', 'SPREAD_LINE']
    df = df.dropna(subset=features)
    
    # 3. Train
    train_df = df.iloc[:-1000]
    test_df = df.iloc[-1000:]
    
    X_train = train_df[features]
    y_train = train_df['TARGET_COVER']
    X_test = test_df[features]
    y_test = test_df['TARGET_COVER']
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    nn = MLPClassifier(hidden_layer_sizes=(32, 16, 8), max_iter=1000, random_state=42)
    nn.fit(X_train_scaled, y_train)
    
    # 4. Save
    with open("projects/nba_betting/models/nba_spread_cover_brain.pkl", "wb") as f:
        pickle.dump({'model': nn, 'scaler': scaler, 'features': features}, f)
    
    # 5. Accuracy Check
    probs = nn.predict_proba(X_test_scaled)[:, 1]
    preds = (probs > 0.52).astype(int)
    if sum(preds) > 0:
        prec = precision_score(y_test, preds)
        print(f"✅ Spread Brain Trained. Precision on Covers: {prec:.2%}")

if __name__ == "__main__":
    train_spread_cover_brain()
