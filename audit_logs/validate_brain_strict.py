import pandas as pd
import numpy as np
import pickle
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score

def validate_master_brain_v2_strict():
    print("--- 🧠 STRICT VALIDATION: NBA MASTER BRAIN V2 ---")
    
    # 1. Load Data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    
    # 2. Re-engineer Features (using only info KNOWN BEFORE the game)
    # Flatten to get team-specific rolling windows
    h = df[['GAME_DATE_home', 'TEAM_ID_home', 'PTS_home', 'FGA_home', 'REB_home', 'TOV_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id', 'PTS_home': 'pts', 'FGA_home': 'fga', 'REB_home': 'reb', 'TOV_home': 'tov'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away', 'PTS_away', 'FGA_away', 'REB_away', 'TOV_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'PTS_away': 'pts', 'FGA_away': 'fga', 'REB_away': 'reb', 'TOV_away': 'tov'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    
    # Rolling 10-game stats shifted by 1 game to prevent leakage
    flat['r_eff'] = (flat.groupby('id')['pts'].transform(lambda x: x.shift(1).rolling(10).mean()) / 
                     flat.groupby('id')['fga'].transform(lambda x: x.shift(1).rolling(10).mean()))
    flat['r_reb'] = flat.groupby('id')['reb'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['r_tov'] = flat.groupby('id')['tov'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['rest'] = flat.groupby('id')['date'].diff().dt.days
    flat['is_b2b'] = (flat['rest'] == 1).astype(int)
    
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    
    # Merge back
    df = df.merge(flat[['date_str', 'id', 'is_b2b', 'r_eff', 'r_reb', 'r_tov']], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'is_b2b': 'h_b2b', 'r_eff': 'h_eff', 'r_reb': 'h_reb', 'r_tov': 'h_tov'})
    df = df.merge(flat[['date_str', 'id', 'is_b2b', 'r_eff', 'r_reb', 'r_tov']], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'is_b2b': 'a_b2b', 'r_eff': 'a_eff', 'r_reb': 'a_reb', 'r_tov': 'a_tov'})
    
    df['sig_reb_diff'] = df['h_reb'] - df['a_reb']
    df['sig_tov_diff'] = df['h_tov'] - df['a_tov']
    df['TARGET'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    
    features = ['h_b2b', 'a_b2b', 'h_eff', 'a_eff', 'sig_reb_diff', 'sig_tov_diff']
    df = df.dropna(subset=features)
    
    # 3. Validation
    train_df = df.iloc[:-1000]
    test_df = df.iloc[-1000:]
    
    X_train = train_df[features]
    y_train = train_df['TARGET']
    X_test = test_df[features]
    y_test = test_df['TARGET']
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    nn = MLPClassifier(hidden_layer_sizes=(32, 16, 8), max_iter=1000, random_state=42)
    nn.fit(X_train_scaled, y_train)
    
    probs = nn.predict_proba(X_test_scaled)[:, 1]
    
    print("\n[Precision by Threshold]")
    for t in [0.50, 0.55, 0.60, 0.62]:
        preds = (probs > t).astype(int)
        vol = sum(preds)
        if vol > 0:
            prec = precision_score(y_test, preds)
            print(f"- Confidence > {t:.0%}: {prec:.2%} Precision ({vol}/1000 games)")

if __name__ == "__main__":
    validate_master_brain_v2_strict()
