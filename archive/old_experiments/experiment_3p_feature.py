import pandas as pd
import numpy as np
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import precision_score
import os

def run_3p_feature_experiment():
    print("\n--- 🧠 EXPERIMENT: 3-POINT VARIANCE AS A FEATURE ---")
    
    # 1. Load & Merge Data
    data_path = "projects/nba_betting/data/dual_sided_historical.csv"
    odds_path = "projects/nba_betting/data/merged_stats_odds.csv"
    
    df = pd.read_csv(data_path)
    odds_df = pd.read_csv(odds_path)
    
    df['GAME_DATE_dt'] = pd.to_datetime(df['GAME_DATE_home'])
    odds_df['GAME_DATE_dt'] = pd.to_datetime(odds_df['GAME_DATE'])
    
    df = df.merge(odds_df[['GAME_DATE_dt', 'TEAM_ID', 'SPREAD_LINE']], 
                 left_on=['GAME_DATE_dt', 'TEAM_ID_home'], right_on=['GAME_DATE_dt', 'TEAM_ID'], how='inner')
    
    # 2. Feature Engineering: 3PAR Rolling
    h = df[['GAME_DATE_dt', 'TEAM_ID_home', 'FG3A_home', 'FGA_home']].copy().rename(columns={
        'GAME_DATE_dt': 'date', 'TEAM_ID_home': 'id', 'FG3A_home': 'fg3a', 'FGA_home': 'fga'
    })
    a = df[['GAME_DATE_away', 'TEAM_ID_away', 'FG3A_away', 'FGA_away']].copy().rename(columns={
        'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'FG3A_away': 'fg3a', 'FGA_away': 'fga'
    })
    
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    flat['3par'] = flat['fg3a'] / flat['fga'].replace(0, np.nan)
    flat['r_3par'] = flat.groupby('id')['3par'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    
    df['date_str'] = df['GAME_DATE_dt'].dt.strftime('%Y-%m-%d')
    df = df.merge(flat[['date_str', 'id', 'r_3par']], left_on=['date_str', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').rename(columns={'r_3par': 'h_3par_r'}).drop(columns=['id'])
    df = df.merge(flat[['date_str', 'id', 'r_3par']], left_on=['date_str', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').rename(columns={'r_3par': 'a_3par_r'}).drop(columns=['id'])
    df['total_3par_r'] = (df['h_3par_r'] + df['a_3par_r']) / 2
    
    # 3. Targets
    df['TARGET'] = (df['PLUS_MINUS_home'] + df['SPREAD_LINE'] > 0).astype(int)
    
    base_features = [c for c in df.columns if '_home' in c or '_away' in c]
    base_features = df[base_features].select_dtypes(include=[np.number]).columns.tolist()
    exclude = ['SEASON_ID_home', 'TEAM_ID_home', 'GAME_ID', 'SEASON_ID_away', 'TEAM_ID_away', 'PLUS_MINUS_home', 'PLUS_MINUS_away']
    base_features = [f for f in base_features if f not in exclude]
    
    new_features = base_features + ['h_3par_r', 'a_3par_r', 'total_3par_r']
    
    # 4. Calibration Splits
    train_df = df[df['SEASON_ID_home'].isin([22021, 22022])].dropna(subset=new_features + ['TARGET'])
    cal_df = df[df['SEASON_ID_home'] == 22024].dropna(subset=new_features + ['TARGET'])
    
    # 5. Train Model A (Baseline)
    scaler_a = RobustScaler()
    X_train_a = scaler_a.fit_transform(train_df[base_features])
    model_a = MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=1000, random_state=42)
    print("Training Model A (Baseline)...")
    model_a.fit(X_train_a, train_df['TARGET'])
    
    # 6. Train Model B (3PAR Enhanced)
    scaler_b = RobustScaler()
    X_train_b = scaler_b.fit_transform(train_df[new_features])
    model_b = MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=1000, random_state=42)
    print("Training Model B (3PAR Enhanced)...")
    model_b.fit(X_train_b, train_df['TARGET'])
    
    # 7. Compare on Calibration Set
    X_cal_a = scaler_a.transform(cal_df[base_features])
    X_cal_b = scaler_b.transform(cal_df[new_features])
    
    cal_df['prob_a'] = model_a.predict_proba(X_cal_a)[:, 1]
    cal_df['prob_b'] = model_b.predict_proba(X_cal_b)[:, 1]
    
    conf_thresh = 0.60
    
    def get_metrics(data, prob_col):
        high_conf = data[(data[prob_col] > conf_thresh) | (data[prob_col] < (1 - conf_thresh))].copy()
        high_conf['win'] = ((high_conf[prob_col] > 0.5) == high_conf['TARGET']).astype(int)
        prec = high_conf['win'].mean() if len(high_conf) > 0 else 0
        return prec, len(high_conf)

    prec_a, vol_a = get_metrics(cal_df, 'prob_a')
    prec_b, vol_b = get_metrics(cal_df, 'prob_b')
    
    print(f"\n[Model A (Baseline)] Precision: {prec_a:.2%} | Vol: {vol_a}")
    print(f"[Model B (3PAR Env)] Precision: {prec_b:.2%} | Vol: {vol_b}")
    
    improvement = prec_b - prec_a
    print(f"\nNet Improvement: {improvement:+.2%}")
    
    if improvement > 0.005:
        print("✅ SUCCESS: Adding 3PAR features improves model performance.")
    else:
        print("❌ FAILED: 3PAR features did not improve precision significantly.")

if __name__ == "__main__":
    run_3p_feature_experiment()
