import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import mean_squared_error

def calculate_confidence_interval():
    print("--- 🏛️ JARVIS WAR ROOM: VARIANCE & CONFIDENCE INTERVAL AUDIT ---")
    
    # 1. Load V6 Margin Brain
    with open("projects/nba_betting/models/nba_margin_brain_v6.pkl", "rb") as f:
        v6 = pickle.load(f)
    model, scaler, features = v6['model'], v6['scaler'], v6['features']
    
    # 2. Load Evaluation Data
    data_path = "projects/nba_betting/data/dual_sided_historical.csv"
    df = pd.read_csv(data_path)
    
    # Feature Engineering (Identical to V6)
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
    
    df['math_edge_base'] = (df['h_r_pm'] - df['a_r_pm']) + 2.5
    df['eff_diff'] = df['h_eff'] - df['a_eff']
    df['reb_diff'] = df['h_r_reb'] - df['a_r_reb']
    df['tov_diff'] = df['h_r_tov'] - df['a_r_tov']
    df['closer_diff'] = df['h_r_ft'] - df['a_r_ft']
    df['rest_sum'] = df['h_is_b2b'] + df['a_is_b2b']
    df['humil_sum'] = df['h_humil'] + df['a_humil']
    df['pace_avg'] = (df['h_pace'] + df['a_pace']) / 2
    df['fg3_diff'] = df['h_r_fg3'] - df['a_r_fg3']
    
    df['TARGET_MARGIN'] = df['PLUS_MINUS_home']
    df = df.dropna(subset=features + ['TARGET_MARGIN']).sort_values('GAME_DATE_home')
    
    split_idx = int(len(df) * 0.8)
    test_df = df.iloc[split_idx:].copy()
    X_test = scaler.transform(test_df[features])
    y_test = test_df['TARGET_MARGIN']
    
    # 3. Calculate Error Statistics
    y_pred = model.predict(X_test)
    residuals = y_test - y_pred
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    std_dev = np.std(residuals)
    
    # Confidence Intervals (Assuming Normal Distribution of residuals)
    # 68% = 1 STD
    # 95% = 1.96 STD
    
    print(f"Residual Std Dev (NBA Noise): {std_dev:.2f} points")
    print(f"RMSE (Prediction Accuracy): {rmse:.2f} points")
    print("-" * 45)
    print(f"68% Confidence Interval (1σ): +/- {std_dev:.1f} pts")
    print(f"95% Confidence Interval (2σ): +/- {std_dev*1.96:.1f} pts")

if __name__ == "__main__":
    calculate_confidence_interval()
