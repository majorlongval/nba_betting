import pandas as pd
import numpy as np
import pickle
from sklearn.calibration import calibration_curve

def optimize_calibrated_roi():
    print("--- 💸 NBA WAR ROOM: CALIBRATED ROI OPTIMIZATION ---")
    
    # 1. Load Models & Data
    with open("projects/nba_betting/models/nba_spread_brain_v5.pkl", "rb") as f:
        v5_spread = pickle.load(f)
    with open("projects/nba_betting/models/moneyline_win_prob_v1.pkl", "rb") as f:
        v1_ml = pickle.load(f)
        
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    odds_df = pd.read_csv("projects/nba_betting/data/merged_stats_odds.csv")
    
    df['GAME_DATE_dt'] = pd.to_datetime(df['GAME_DATE_home'])
    odds_df['GAME_DATE_dt'] = pd.to_datetime(odds_df['GAME_DATE'])
    merged = df.merge(odds_df[['GAME_DATE_dt', 'TEAM_ID', 'SPREAD_LINE']], 
                 left_on=['GAME_DATE_dt', 'TEAM_ID_home'], right_on=['GAME_DATE_dt', 'TEAM_ID'], how='inner')
    
    # Feature Engineering
    h = merged[['GAME_DATE_home', 'TEAM_ID_home', 'PTS_home', 'FGA_home', 'REB_home', 'TOV_home', 'FT_PCT_home', 'PLUS_MINUS_home', 'FG3_PCT_home', 'AST_home', 'STL_home', 'BLK_home', 'FG_PCT_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id', 'PTS_home': 'pts', 'FGA_home': 'fga', 'REB_home': 'reb', 'TOV_home': 'tov', 'FT_PCT_home': 'ft', 'PLUS_MINUS_home': 'pm', 'FG3_PCT_home': 'fg3', 'AST_home': 'ast', 'STL_home': 'stl', 'BLK_home': 'blk', 'FG_PCT_home': 'fg'})
    a = merged[['GAME_DATE_away', 'TEAM_ID_away', 'PTS_away', 'FGA_away', 'REB_away', 'TOV_away', 'FT_PCT_away', 'PLUS_MINUS_away', 'FG3_PCT_away', 'AST_away', 'STL_away', 'BLK_away', 'FG_PCT_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'PTS_away': 'pts', 'FGA_away': 'fga', 'REB_away': 'reb', 'TOV_away': 'tov', 'FT_PCT_away': 'ft', 'PLUS_MINUS_away': 'pm', 'FG3_PCT_away': 'fg3', 'AST_away': 'ast', 'STL_away': 'stl', 'BLK_away': 'blk', 'FG_PCT_away': 'fg'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    for col in ['pts', 'fga', 'reb', 'tov', 'ft', 'pm', 'fg3', 'ast', 'stl', 'blk', 'fg']:
        flat[f'r_{col}'] = flat.groupby('id')[col].transform(lambda x: x.shift(1).rolling(10).mean())
    cols = ['date_str', 'id', 'r_pm', 'eff', 'r_reb', 'r_tov', 'r_ft', 'is_b2b', 'humil', 'r_fga', 'r_fg3', 'r_pts', 'r_ast', 'r_stl', 'r_blk', 'r_fg']
    flat['eff'] = flat['r_pts'] / flat['r_fga'].replace(0, np.nan)
    flat['humil'] = (flat.groupby('id')['pm'].transform(lambda x: x.shift(1)) < -20).astype(int)
    flat['is_b2b'] = (flat.groupby('id')['date'].diff().dt.days == 1).astype(int)
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    merged = merged.merge(flat[cols], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={c: f'h_{c}' for c in cols[2:]})
    merged = merged.merge(flat[cols], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={c: f'a_{c}' for c in cols[2:]})
    
    # Differential Inputs
    merged['math_edge'] = (merged['h_r_pm'] - merged['a_r_pm']) + 2.5
    merged['eff_diff'] = merged['h_eff'] - merged['a_eff']
    merged['reb_diff'] = merged['h_r_reb'] - merged['a_r_reb']
    merged['tov_diff'] = merged['h_r_tov'] - merged['a_r_tov']
    merged['closer_diff'] = merged['h_r_ft'] - merged['a_r_ft']
    merged['rest_sum'] = merged['h_is_b2b'] + merged['a_is_b2b']
    merged['humil_sum'] = merged['h_humil'] + merged['a_humil']
    merged['pace_avg'] = (merged['h_r_fga'] + merged['a_r_fga']) / 2
    merged['fg3_diff'] = merged['h_r_fg3'] - merged['a_r_fg3']
    ml_map = {'PTS': 'r_pts', 'FG_PCT': 'r_fg', 'FG3_PCT': 'r_fg3', 'REB': 'r_reb', 'AST': 'r_ast', 'STL': 'r_stl', 'BLK': 'r_blk', 'TOV': 'r_tov', 'PLUS_MINUS': 'r_pm'}
    ml_features = [f'{f}_DIFF_ROLL10' for f in ml_map.keys()]
    for f_v1, f_flat in ml_map.items():
        merged[f'{f_v1}_DIFF_ROLL10'] = merged[f'h_{f_flat}'] - merged[f'a_{f_flat}']
    
    merged['TARGET_SPREAD'] = (merged['PLUS_MINUS_home'] + merged['SPREAD_LINE'] > 0).astype(int)
    merged['TARGET_ML'] = (merged['PLUS_MINUS_home'] > 0).astype(int)
    
    # 2. CALIBRATED ROI SWEEP
    def sweep_calibrated(name, model, scaler, features, target_col, standard_odds=1.91):
        clean = merged.dropna(subset=features + [target_col]).sort_values('GAME_DATE_home')
        split_idx = int(len(clean) * 0.8)
        test_df = clean.iloc[split_idx:].copy()
        X = scaler.transform(test_df[features]) if scaler else test_df[features]
        test_df['win_prob'] = model.predict_proba(X)[:, 1]
        
        print(f"\n[{name} CALIBRATED ROI]")
        print(f"{'CONF (RAW)':<10} | {'TRUE WIN RATE':<12} | {'ROI % (-110)'} | {'VOLUME'}")
        print("-" * 55)
        
        results = []
        for t in np.arange(0.50, 0.96, 0.05):
            matches = test_df[test_df['win_prob'] > t]
            if len(matches) < 10: break
            win_rate = matches[target_col].mean()
            roi = (win_rate * standard_odds - 1) * 100
            print(f"{t:>9.2f}  | {win_rate:>11.1%} | {roi:>9.1f}% | {len(matches):>6}")
            results.append({'t': t, 'roi': roi, 'win_rate': win_rate})
        
        best = max(results, key=lambda x: x['roi'])
        print(f"🚀 Peak Calibrated ROI for {name}: {best['roi']:.1f}% at {best['t']:.2f} threshold.")

    sweep_calibrated("SPREAD V5", v5_spread['model'], v5_spread['scaler'], v5_spread['features'], 'TARGET_SPREAD')
    sweep_calibrated("MONEYLINE V1", v1_ml, None, ml_features, 'TARGET_ML')

if __name__ == "__main__":
    optimize_calibrated_roi()
