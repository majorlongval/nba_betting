import pandas as pd
import numpy as np
import joblib
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_absolute_error
import os

def run_3p_variance_experiment():
    print("\n--- 🏹 EXPERIMENT: 3-POINT VARIANCE SHIELD ---")
    
    data_path = "projects/nba_betting/data/dual_sided_historical.csv"
    df = pd.read_csv(data_path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE_home'])
    
    # 1. Feature Engineering: 3-Point Attempt Rate (3PAR)
    # 3PAR = FG3A / FGA
    
    h = df[['GAME_DATE', 'TEAM_ID_home', 'FG3A_home', 'FGA_home', 'PLUS_MINUS_home']].copy().rename(columns={
        'GAME_DATE': 'date', 'TEAM_ID_home': 'id', 'FG3A_home': 'fg3a', 'FGA_home': 'fga', 'PLUS_MINUS_home': 'pm'
    })
    a = df[['GAME_DATE_away', 'TEAM_ID_away', 'FG3A_away', 'FGA_away', 'PLUS_MINUS_away']].copy().rename(columns={
        'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'FG3A_away': 'fg3a', 'FGA_away': 'fga', 'PLUS_MINUS_away': 'pm'
    })
    
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    flat['3par'] = flat['fg3a'] / flat['fga'].replace(0, np.nan)
    
    # Rolling 10-game 3PAR
    flat['r_3par'] = flat.groupby('id')['3par'].transform(lambda x: x.shift(1).rolling(10).mean())
    
    # 2. Merge back to main df
    df['date_str'] = df['GAME_DATE'].dt.strftime('%Y-%m-%d')
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    
    df = df.merge(flat[['date_str', 'id', 'r_3par']], left_on=['date_str', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').rename(columns={'r_3par': 'h_3par_r'}).drop(columns=['id'])
    df = df.merge(flat[['date_str', 'id', 'r_3par']], left_on=['date_str', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').rename(columns={'r_3par': 'a_3par_r'}).drop(columns=['id'])
    
    df['total_3par_r'] = (df['h_3par_r'] + df['a_3par_r']) / 2
    
    # 3. Splits
    # Train: 22021, 22022
    # Test (-2): 22023
    # Calibrate (-1): 22024
    
    train_df = df[df['SEASON_ID_home'].isin([22021, 22022])].dropna()
    test_df = df[df['SEASON_ID_home'] == 22023].dropna()
    cal_df = df[df['SEASON_ID_home'] == 22024].dropna()
    
    # Features from V17 style (Minimal set for this experiment)
    features = ['h_3par_r', 'a_3par_r', 'total_3par_r'] 
    # We want to see if adding these helps or if filtering by them helps.
    # First, let's train a baseline model (without 3par) and see how error relates to 3par.
    
    base_features = [c for c in train_df.columns if '_home' in c or '_away' in c]
    # Filter to numeric only
    base_features = train_df[base_features].select_dtypes(include=[np.number]).columns.tolist()
    exclude = ['SEASON_ID_home', 'TEAM_ID_home', 'GAME_ID', 'SEASON_ID_away', 'TEAM_ID_away', 'PLUS_MINUS_home', 'PLUS_MINUS_away']
    base_features = [f for f in base_features if f not in exclude]
    
    X_train = train_df[base_features]
    y_train = train_df['PLUS_MINUS_home']
    
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    print(f"Training Baseline Model on {len(base_features)} features...")
    model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # 4. Analyze Correlation of Error with 3PAR on Test Set (-2)
    X_test_scaled = scaler.transform(test_df[base_features])
    test_df['pred_pm'] = model.predict(X_test_scaled)
    test_df['abs_error'] = abs(test_df['pred_pm'] - test_df['PLUS_MINUS_home'])
    
    print("\n--- Correlation Analysis (Test Set 22023) ---")
    corr = test_df[['abs_error', 'total_3par_r']].corr().iloc[0, 1]
    print(f"Correlation (Abs Error vs Total 3PAR): {corr:.4f}")
    
    # Bin by 3PAR
    test_df['3par_bin'] = pd.qcut(test_df['total_3par_r'], 5, labels=['Very Low', 'Low', 'Mid', 'High', 'Very High'])
    error_by_bin = test_df.groupby('3par_bin')['abs_error'].mean()
    print("\nMean Absolute Error by 3PAR Bin:")
    print(error_by_bin)
    
    # 5. Calibration (-1): Can we filter?
    X_cal_scaled = scaler.transform(cal_df[base_features])
    cal_df['pred_pm'] = model.predict(X_cal_scaled)
    cal_df['abs_error'] = abs(cal_df['pred_pm'] - cal_df['PLUS_MINUS_home'])
    
    # Define a "High Variance" threshold (e.g., top 20% of 3PAR)
    thresh = test_df['total_3par_r'].quantile(0.8)
    print(f"\nSetting 'Variance Shield' at 3PAR > {thresh:.4f}")
    
    low_var_cal = cal_df[cal_df['total_3par_r'] <= thresh]
    high_var_cal = cal_df[cal_df['total_3par_r'] > thresh]
    
    print(f"Cal (-1) Baseline MAE: {cal_df['abs_error'].mean():.2f}")
    print(f"Cal (-1) Shielded MAE: {low_var_cal['abs_error'].mean():.2f}")
    print(f"Cal (-1) High Var MAE: {high_var_cal['abs_error'].mean():.2f}")
    
    improvement = cal_df['abs_error'].mean() - low_var_cal['abs_error'].mean()
    print(f"\nMAE Improvement with Shield: {improvement:.4f}")

if __name__ == "__main__":
    run_3p_variance_experiment()
