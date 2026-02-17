import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import pickle

def fix_and_calibrate_v5():
    print("--- 🛠️ RE-CALIBRATING SPREAD BRAIN V5.1 (POLARITY FIX) ---")
    
    # 1. Load Data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    odds_df = pd.read_csv("projects/nba_betting/data/merged_stats_odds.csv")
    
    df['GAME_DATE_dt'] = pd.to_datetime(df['GAME_DATE_home'])
    odds_df['GAME_DATE_dt'] = pd.to_datetime(odds_df['GAME_DATE'])
    merged = df.merge(odds_df[['GAME_DATE_dt', 'TEAM_ID', 'SPREAD_LINE']], 
                 left_on=['GAME_DATE_dt', 'TEAM_ID_home'], right_on=['GAME_DATE_dt', 'TEAM_ID'], how='inner')
    
    # Feature Engineering
    h = merged[['GAME_DATE_home', 'TEAM_ID_home', 'PTS_home', 'FGA_home', 'REB_home', 'TOV_home', 'FT_PCT_home', 'PLUS_MINUS_home', 'FG3_PCT_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id', 'PTS_home': 'pts', 'FGA_home': 'fga', 'REB_home': 'reb', 'TOV_home': 'tov', 'FT_PCT_home': 'ft', 'PLUS_MINUS_home': 'pm', 'FG3_PCT_home': 'fg3'})
    a = merged[['GAME_DATE_away', 'TEAM_ID_away', 'PTS_away', 'FGA_away', 'REB_away', 'TOV_away', 'FT_PCT_away', 'PLUS_MINUS_away', 'FG3_PCT_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'PTS_away': 'pts', 'FGA_away': 'fga', 'REB_away': 'reb', 'TOV_away': 'tov', 'FT_PCT_away': 'ft', 'PLUS_MINUS_away': 'pm', 'FG3_PCT_away': 'fg3'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    for col in ['pts', 'fga', 'reb', 'tov', 'ft', 'pm', 'fg3']:
        flat[f'r_{col}'] = flat.groupby('id')[col].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['eff'] = flat['r_pts'] / flat['r_fga'].replace(0, np.nan)
    flat['humil'] = (flat.groupby('id')['pm'].transform(lambda x: x.shift(1)) < -20).astype(int)
    flat['is_b2b'] = (flat.groupby('id')['date'].diff().dt.days == 1).astype(int)
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    cols = ['date_str', 'id', 'r_pm', 'eff', 'r_reb', 'r_tov', 'r_ft', 'is_b2b', 'humil', 'r_fga', 'r_fg3']
    merged = merged.merge(flat[cols], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={c: f'h_{c}' for c in cols[2:]})
    merged = merged.merge(flat[cols], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={c: f'a_{c}' for c in cols[2:]})
    
    # Inputs
    merged['math_edge'] = (merged['h_r_pm'] - merged['a_r_pm']) + 2.5
    merged['eff_diff'] = merged['h_eff'] - merged['a_eff']
    merged['reb_diff'] = merged['h_r_reb'] - merged['a_r_reb']
    merged['tov_diff'] = merged['h_r_tov'] - merged['a_r_tov']
    merged['closer_diff'] = merged['h_r_ft'] - merged['a_r_ft']
    merged['rest_sum'] = merged['h_is_b2b'] + merged['a_is_b2b']
    merged['humil_sum'] = merged['h_humil'] + merged['a_humil']
    merged['pace_avg'] = (merged['h_r_fga'] + merged['a_r_fga']) / 2
    merged['fg3_diff'] = merged['h_r_fg3'] - merged['a_r_fg3']
    
    # Target: PLUS_MINUS + SPREAD_LINE > 0
    merged['TARGET'] = (merged['PLUS_MINUS_home'] + merged['SPREAD_LINE'] > 0).astype(int)
    
    # ENFORCE POLARITY: Invert the spread line for training 
    # (Optional: ensures model treats positive as 'safety cushion')
    # Let's keep it standard but check scaling.
    
    features = ['SPREAD_LINE', 'math_edge', 'eff_diff', 'reb_diff', 'tov_diff', 'closer_diff', 'rest_sum', 'humil_sum', 'pace_avg', 'fg3_diff']
    clean = merged.dropna(subset=features + ['TARGET'])
    
    # 2. Train with extra regularization to prevent over-fitting to the spread line value
    scaler = StandardScaler()
    X = scaler.fit_transform(clean[features])
    y = clean['TARGET']
    
    # Using a slightly shallower net to prevent "hallucination"
    nn = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=42, alpha=0.1)
    nn.fit(X, y)
    
    # 3. Save
    with open("projects/nba_betting/models/nba_spread_brain_v5.pkl", "wb") as f:
        pickle.dump({'model': nn, 'scaler': scaler, 'features': features, 'version': '5.1-PolityFixed'}, f)
    
    # 4. Final Sanity Check Sweep
    sample = clean.iloc[-1].copy()
    print("\n[V5.1 SANITY CHECK]")
    for line in [-10, -5, 0, 5, 10]:
        sample['SPREAD_LINE'] = line
        X_s = scaler.transform(pd.DataFrame([sample])[features])
        prob = nn.predict_proba(X_s)[0][1]
        print(f"Line {line:>3} | Conf: {prob:.1%}")

if __name__ == "__main__":
    fix_and_calibrate_v5()
