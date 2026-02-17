import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import precision_score

def sweep_thresholds():
    print("--- 🧠 MASTER BRAIN: PRECISION SWEEP AUDIT ---")
    
    # Load the audited model
    with open("projects/nba_betting/models/nba_master_brain_v4.pkl", "rb") as f:
        brain = pickle.load(f)
    
    model = brain['model']
    scaler = brain['scaler']
    features = brain['features']
    
    # Load and prepare the evaluation data (the test set from the last audit)
    data_path = "projects/nba_betting/data/dual_sided_historical.csv"
    odds_path = "projects/nba_betting/data/merged_stats_odds.csv"
    df = pd.read_csv(data_path)
    odds_df = pd.read_csv(odds_path)
    
    df['GAME_DATE_dt'] = pd.to_datetime(df['GAME_DATE_home'])
    odds_df['GAME_DATE_dt'] = pd.to_datetime(odds_df['GAME_DATE'])
    df = df.merge(odds_df[['GAME_DATE_dt', 'TEAM_ID', 'SPREAD_LINE']], 
                 left_on=['GAME_DATE_dt', 'TEAM_ID_home'], 
                 right_on=['GAME_DATE_dt', 'TEAM_ID'], 
                 how='inner')
    
    # Feature Engineering (Repeat from audit_brain.py)
    h = df[['GAME_DATE_home', 'TEAM_ID_home', 'PTS_home', 'FGA_home', 'REB_home', 'TOV_home', 'FT_PCT_home', 'PLUS_MINUS_home', 'FG3_PCT_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id', 'PTS_home': 'pts', 'FGA_home': 'fga', 'REB_home': 'reb', 'TOV_home': 'tov', 'FT_PCT_home': 'ft', 'PLUS_MINUS_home': 'pm', 'FG3_PCT_home': 'fg3'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away', 'PTS_away', 'FGA_away', 'REB_away', 'TOV_away', 'FT_PCT_away', 'PLUS_MINUS_away', 'FG3_PCT_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'PTS_away': 'pts', 'FGA_away': 'fga', 'REB_away': 'reb', 'TOV_away': 'tov', 'FT_PCT_away': 'ft', 'PLUS_MINUS_away': 'pm', 'FG3_PCT_away': 'fg3'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    for col in ['pts', 'fga', 'reb', 'tov', 'ft', 'pm', 'fg3']:
        flat[f'r_{col}'] = flat.groupby('id')[col].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['is_b2b'] = (flat.groupby('id')['date'].diff().dt.days == 1).astype(int)
    flat['eff'] = flat['r_pts'] / flat['r_fga'].replace(0, np.nan)
    flat['humil'] = (flat.groupby('id')['pm'].transform(lambda x: x.shift(1)) < -20).astype(int)
    flat['pace'] = flat['r_fga']
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    cols = ['date_str', 'id', 'r_pm', 'eff', 'r_reb', 'r_tov', 'r_ft', 'is_b2b', 'humil', 'pace', 'r_fg3']
    df = df.merge(flat[cols], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={c: f'h_{c}' for c in cols[2:]})
    df = df.merge(flat[cols], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={c: f'a_{c}' for c in cols[2:]})
    df['math_edge'] = (df['h_r_pm'] - df['a_r_pm']) + 2.5 + df['SPREAD_LINE']
    df['eff_diff'] = df['h_eff'] - df['a_eff']
    df['reb_diff'] = df['h_r_reb'] - df['a_r_reb']
    df['tov_diff'] = df['h_r_tov'] - df['a_r_tov']
    df['closer_diff'] = df['h_r_ft'] - df['a_r_ft']
    df['rest_sum'] = df['h_is_b2b'] + df['a_is_b2b']
    df['humil_sum'] = df['h_humil'] + df['a_humil']
    df['pace_avg'] = (df['h_pace'] + df['a_pace']) / 2
    df['fg3_diff'] = df['h_r_fg3'] - df['a_r_fg3']
    df['TARGET'] = (df['PLUS_MINUS_home'] + df['SPREAD_LINE'] > 0).astype(int)
    df = df.dropna(subset=features + ['TARGET']).sort_values('GAME_DATE_home')
    
    split_idx = int(len(df) * 0.8)
    test_df = df.iloc[split_idx:]
    X_test = scaler.transform(test_df[features])
    y_test = test_df['TARGET']
    
    probs = model.predict_proba(X_test)[:, 1]
    
    print(f"{'THRESHOLD':<10} | {'PRECISION':<15} | {'VOLUME':<10}")
    print("-" * 45)
    for t in np.arange(0.5, 0.85, 0.05):
        preds = (probs > t).astype(int)
        vol = sum(preds)
        if vol < 10: break
        prec = precision_score(y_test, preds)
        print(f"{t:.2f}        | {prec:>14.2%} | {vol:>10}")

if __name__ == "__main__":
    sweep_thresholds()
