import pandas as pd
import numpy as np
import joblib
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_absolute_error, r2_score
import sys
import os

def run_totals_sum_experiment():
    print("\n--- 🏟️ TOTALS EXPERIMENT: SUM FEATURES ---")
    
    # 1. Load pre-engineered df from auditor (to save time)
    # (Actually we'll just use the logic from train_totals_v2)
    hist_path = "projects/nba_betting/data/dual_sided_2014_2025.csv"
    gap_path = "projects/nba_betting/data/star_gaps_sharps.csv"
    
    df = pd.read_csv(hist_path)
    gaps = pd.read_csv(gap_path)
    gaps['match_id'] = gaps['match_id'].astype(str)
    df['GAME_ID'] = df['GAME_ID'].astype(str)
    df = df.merge(gaps[['match_id', 'h_star_gap', 'a_star_gap', 'star_gap_diff']], left_on='GAME_ID', right_on='match_id', how='inner')
    df['TOTAL_PTS_TARGET'] = df['PTS_home'] + df['PTS_away']
    
    # Manual Rolling 10 (Lagged)
    h_cols = [c for c in df.columns if '_home' in c and c not in ['SEASON_ID_home', 'TEAM_ID_home', 'GAME_DATE_home', 'MATCHUP_home', 'WL_home', 'VIDEO_AVAILABLE_home', 'Is_Home_home']]
    h_df = df[['GAME_DATE_home', 'TEAM_ID_home'] + h_cols].rename(columns={c: c.replace('_home', '') for c in h_cols + ['TEAM_ID_home', 'GAME_DATE_home']})
    a_cols = [c for c in df.columns if '_away' in c and c not in ['SEASON_ID_away', 'TEAM_ID_away', 'GAME_DATE_away', 'MATCHUP_away', 'WL_away', 'VIDEO_AVAILABLE_away', 'Is_Home_away']]
    a_df = df[['GAME_DATE_home', 'TEAM_ID_away'] + a_cols].rename(columns={c: c.replace('_away', '') for c in a_cols + ['TEAM_ID_away', 'GAME_DATE_home']})
    flat = pd.concat([h_df, a_df]).sort_values(['TEAM_ID', 'GAME_DATE'])
    
    stat_cols = [c for c in flat.select_dtypes(include=[np.number]).columns if c not in ['TEAM_ID']]
    for col in stat_cols:
        flat[f'r_{col}'] = flat.groupby('TEAM_ID')[col].transform(lambda x: x.shift(1).rolling(10).mean())
    
    flat['date_str'] = pd.to_datetime(flat['GAME_DATE']).dt.strftime('%Y-%m-%d')
    df['date_str'] = pd.to_datetime(df['GAME_DATE_home']).dt.strftime('%Y-%m-%d')
    
    r_cols = [f'r_{c}' for c in stat_cols]
    df = df.merge(flat[['date_str', 'TEAM_ID'] + r_cols], left_on=['date_str', 'TEAM_ID_home'], right_on=['date_str', 'TEAM_ID'], how='left').rename(columns={c: f'h_{c}' for c in r_cols}).drop(columns=['TEAM_ID'])
    df = df.merge(flat[['date_str', 'TEAM_ID'] + r_cols], left_on=['date_str', 'TEAM_ID_away'], right_on=['date_str', 'TEAM_ID'], how='left').rename(columns={c: f'a_{c}' for c in r_cols}).drop(columns=['TEAM_ID'])
    
    # NEW: SUM FEATURES
    for col in stat_cols:
        df[f'sum_r_{col}'] = df[f'h_r_{col}'] + df[f'a_r_{col}']
        
    sum_features = [f'sum_r_{c}' for c in stat_cols] + ['h_star_gap', 'a_star_gap', 'days_into_season']
    # Add days_into_season
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE_home'])
    df['SEASON_ID_home'] = df['SEASON_ID_home'].astype(int)
    season_starts = df.groupby('SEASON_ID_home')['GAME_DATE'].transform('min')
    df['days_into_season'] = (df['GAME_DATE'] - season_starts).dt.days
    
    train_df = df[df['SEASON_ID_home'].isin([22021, 22022])].dropna()
    test_df = df[df['SEASON_ID_home'] == 22024].dropna()
    
    X_train = train_df[sum_features]
    y_train = train_df['TOTAL_PTS_TARGET']
    
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_train)
    
    model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
    model.fit(X_scaled, y_train)
    
    X_test = scaler.transform(test_df[sum_features])
    preds = model.predict(X_test)
    mae = mean_absolute_error(test_df['TOTAL_PTS_TARGET'], preds)
    print(f"Sum-Features MAE: {mae:.2f}")

if __name__ == "__main__":
    run_totals_sum_experiment()
