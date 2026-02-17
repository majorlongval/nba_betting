import pandas as pd
import numpy as np
import pickle
from sklearn.calibration import calibration_curve

def audit_v5_2_calibration():
    print("--- 🔬 WAR ROOM: SPREAD BRAIN V5.2 CALIBRATION AUDIT ---")
    
    # 1. Load Model & Data
    with open("projects/nba_betting/models/nba_spread_brain_v5.pkl", "rb") as f:
        v5_2 = pickle.load(f)
    
    data_path = "projects/nba_betting/data/dual_sided_historical.csv"
    odds_path = "projects/nba_betting/data/merged_stats_odds.csv"
    df = pd.read_csv(data_path)
    odds_df = pd.read_csv(odds_path)
    
    # Market Merge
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
    merged['math_edge'] = (merged['h_r_pm'] - merged['a_r_pm']) + 2.5
    merged['eff_diff'] = merged['h_eff'] - merged['a_eff']
    merged['reb_diff'] = merged['h_r_reb'] - merged['a_r_reb']
    merged['tov_diff'] = merged['h_r_tov'] - merged['a_r_tov']
    merged['closer_diff'] = merged['h_r_ft'] - merged['a_r_ft']
    merged['rest_sum'] = merged['h_is_b2b'] + merged['a_is_b2b']
    merged['humil_sum'] = merged['h_humil'] + merged['a_humil']
    merged['pace_avg'] = (merged['h_r_fga'] + merged['a_r_fga']) / 2
    merged['fg3_diff'] = merged['h_r_fg3'] - merged['a_r_fg3']
    merged['TARGET'] = (merged['PLUS_MINUS_home'] + merged['SPREAD_LINE'] > 0).astype(int)
    
    clean = merged.dropna(subset=v5_2['features'] + ['TARGET'])
    probs = v5_2['model'].predict_proba(clean[v5_2['features']])[:, 1]
    
    prob_true, prob_pred = calibration_curve(clean['TARGET'], probs, n_bins=10)
    
    print(f"\n[SPREAD BRAIN V5.2 RELIABILITY]")
    print(f"{'PREDICTED CONF':<15} | {'ACTUAL WIN RATE':<15}")
    print("-" * 35)
    for p_pred, p_true in zip(prob_pred, prob_true):
        print(f"{p_pred:>14.1%} | {p_true:>14.1%}")

if __name__ == "__main__":
    audit_v5_2_calibration()
