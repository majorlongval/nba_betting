import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
from sklearn.metrics import precision_score
import os

def build_v13_1_timeweighted():
    print("--- 🧠 TRAINING MASTER BRAIN V13.1: TIME-DECAY REINFORCEMENT ---")
    
    # 1. Load Data
    data_path = "projects/nba_betting/data/dual_sided_historical.csv"
    odds_df = pd.read_csv("projects/nba_betting/data/merged_stats_odds.csv")
    df = pd.read_csv(data_path)
    
    # Market Merge
    df['GAME_DATE_dt'] = pd.to_datetime(df['GAME_DATE_home'])
    odds_df['GAME_DATE_dt'] = pd.to_datetime(odds_df['GAME_DATE'])
    merged = df.merge(odds_df[['GAME_DATE_dt', 'TEAM_ID', 'SPREAD_LINE']], 
                 left_on=['GAME_DATE_dt', 'TEAM_ID_home'], right_on=['GAME_DATE_dt', 'TEAM_ID'], how='inner')
    
    # 2. Honest Signal Engineering
    h = merged[['GAME_DATE_home', 'TEAM_ID_home', 'PTS_home', 'FGA_home', 'REB_home', 'TOV_home', 'FT_PCT_home', 'PLUS_MINUS_home', 'FG3_PCT_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id', 'PTS_home': 'pts', 'FGA_home': 'fga', 'REB_home': 'reb', 'TOV_home': 'tov', 'FT_PCT_home': 'ft', 'PLUS_MINUS_home': 'pm', 'FG3_PCT_home': 'fg3'})
    a = merged[['GAME_DATE_away', 'TEAM_ID_away', 'PTS_away', 'FGA_away', 'REB_away', 'TOV_away', 'FT_PCT_away', 'PLUS_MINUS_away', 'FG3_PCT_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'PTS_away': 'pts', 'FGA_away': 'fga', 'REB_away': 'reb', 'TOV_away': 'tov', 'FT_PCT_away': 'ft', 'PLUS_MINUS_away': 'pm', 'FG3_PCT_away': 'fg3'})
    flat = pd.concat([h, a], ignore_index=True).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    for col in ['pts', 'fga', 'reb', 'tov', 'ft', 'pm', 'fg3']:
        flat[f'r_{col}'] = flat.groupby('id')[col].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['eff'] = flat['r_pts'] / flat['r_fga'].replace(0, np.nan)
    flat['is_b2b'] = (flat.groupby('id')['date'].diff().dt.days == 1).astype(int)
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    cols = ['date_str', 'id', 'r_pm', 'eff', 'r_reb', 'r_tov', 'r_ft', 'is_b2b', 'r_fg3']
    merged = merged.merge(flat[cols], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={c: f'h_{c}' for c in cols[2:]})
    merged = merged.merge(flat[cols], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={c: f'a_{c}' for c in cols[2:]})
    
    merged['math_edge'] = (merged['h_r_pm'] - merged['a_r_pm']) + 2.5
    merged['eff_diff'] = merged['h_eff'] - merged['a_eff']
    merged['reb_diff'] = merged['h_r_reb'] - merged['a_r_reb']
    merged['tov_diff'] = merged['h_r_tov'] - merged['a_r_tov']
    merged['TARGET'] = (merged['PLUS_MINUS_home'] + merged['SPREAD_LINE'] > 0).astype(int)
    
    features = ['SPREAD_LINE', 'math_edge', 'eff_diff', 'reb_diff', 'tov_diff']
    clean = merged.dropna(subset=features + ['TARGET']).sort_values('GAME_DATE_home')
    
    # 3. SEGMENTATION (Strict Lockdown)
    # Holdout Season (The Audit Set) starts March 5, 2024
    audit_start = pd.to_datetime('2024-03-05')
    train_df = clean[clean['GAME_DATE_dt'] < audit_start].copy()
    holdout_df = clean[clean['GAME_DATE_dt'] >= audit_start].copy()
    
    print(f"Training on historical: {len(train_df)} games.")
    print(f"Auditing on untouched: {len(holdout_df)} games.")
    
    # 4. APPLY TIME-DECAY (Training Set Only)
    # Newer games in the training set get higher weight
    max_train_date = train_df['GAME_DATE_dt'].max()
    train_df['days_old'] = (max_train_date - train_df['GAME_DATE_dt']).dt.days
    train_df['weight'] = np.exp(-train_df['days_old'] / 365) # 1-year decay constant
    
    # 5. Train XGBoost Monotonic
    params = {
        'n_estimators': 500,
        'max_depth': 4,
        'learning_rate': 0.05,
        'monotone_constraints': (1, 0, 0, 0, 0),
        'random_state': 42
    }
    model = xgb.XGBClassifier(**params)
    model.fit(train_df[features], train_df['TARGET'], sample_weight=train_df['weight'])
    
    # 6. Audit on UNTOUCHED Holdout
    probs = model.predict_proba(holdout_df[features])[:, 1]
    print(f"\n--- V13.1 TIME-DECAY AUDIT (UNTOUCHED HOLDOUT) ---")
    print(f"{'THRESHOLD':<10} | {'PRECISION':<15} | {'VOLUME'}")
    print("-" * 45)
    for t in [0.55, 0.60, 0.65, 0.70]:
        matches = (probs > t)
        if sum(matches) < 10: break
        prec = precision_score(holdout_df['TARGET'][matches], np.ones(sum(matches)))
        print(f"{t:>9.0%} | {prec:>14.2%} | {sum(matches)}")

if __name__ == "__main__":
    build_v13_1_timeweighted()
