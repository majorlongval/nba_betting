import pandas as pd
import numpy as np
import pickle
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, accuracy_score

def validate_master_brain_v2():
    print("--- 🧠 VALIDATING NBA MASTER BRAIN V2 ---")
    
    # 1. Load Data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    
    # 2. Re-engineer Features (same as training)
    h = df[['GAME_DATE_home', 'TEAM_ID_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    flat['rest'] = flat.groupby('id')['date'].diff().dt.days
    flat['is_b2b'] = (flat['rest'] == 1).astype(int)
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    
    df = df.merge(flat[['date_str', 'id', 'is_b2b']], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'is_b2b': 'h_b2b'})
    df = df.merge(flat[['date_str', 'id', 'is_b2b']], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'is_b2b': 'a_b2b'})
    
    df['h_eff'] = df['PTS_home'] / df['FGA_home']
    df['a_eff'] = df['PTS_away'] / df['FGA_away']
    df['reb_diff'] = df['REB_home'] - df['REB_away']
    df['tov_diff'] = df['TOV_home'] - df['TOV_away']
    df['TARGET'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    
    features = ['h_b2b', 'a_b2b', 'h_eff', 'a_eff', 'reb_diff', 'tov_diff']
    df = df.dropna(subset=features)
    
    # 3. Time-based Split (Last 500 games for testing)
    train_df = df.iloc[:-500]
    test_df = df.iloc[-500:]
    
    X_train = train_df[features]
    y_train = train_df['TARGET']
    X_test = test_df[features]
    y_test = test_df['TARGET']
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 4. Neural Net
    nn = MLPClassifier(hidden_layer_sizes=(32, 16, 8), max_iter=1000, random_state=42)
    nn.fit(X_train_scaled, y_train)
    
    # 5. Precise Analysis
    probs = nn.predict_proba(X_test_scaled)[:, 1]
    
    print("\n[Precision by Threshold]")
    for t in [0.50, 0.55, 0.60, 0.65]:
        preds = (probs > t).astype(int)
        vol = sum(preds)
        if vol > 0:
            prec = precision_score(y_test, preds)
            print(f"- Confidence > {t:.0%}: {prec:.2%} Precision ({vol}/{len(test_df)} games)")

if __name__ == "__main__":
    validate_master_brain_v2()
