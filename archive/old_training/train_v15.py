import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
from sklearn.metrics import precision_score
import os

def build_super_hybrid_v15():
    print("--- 🧠 TRAINING MASTER BRAIN V15: THE SUPER-HYBRID ---")
    
    # 1. Load data
    df_raw = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    odds_df = pd.read_csv("projects/nba_betting/data/merged_stats_odds.csv")
    
    df_raw['GAME_DATE_dt'] = pd.to_datetime(df_raw['GAME_DATE_home'])
    odds_df['GAME_DATE_dt'] = pd.to_datetime(odds_df['GAME_DATE'])
    merged = df_raw.merge(odds_df[['GAME_DATE_dt', 'TEAM_ID', 'SPREAD_LINE']], 
                 left_on=['GAME_DATE_dt', 'TEAM_ID_home'], right_on=['GAME_DATE_dt', 'TEAM_ID'], how='inner')
    
    # 2. Engineering ALL Signals (Agent Store Prototypes)
    print("Collecting Testimony from the Agent Store...")
    h = merged[['GAME_DATE_home', 'TEAM_ID_home', 'PTS_home', 'FGA_home', 'REB_home', 'TOV_home', 'PLUS_MINUS_home', 'FG_PCT_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id', 'PTS_home': 'pts', 'FGA_home': 'fga', 'REB_home': 'reb', 'TOV_home': 'tov', 'PLUS_MINUS_home': 'pm', 'FG_PCT_home': 'fg'})
    a = merged[['GAME_DATE_away', 'TEAM_ID_away', 'PTS_away', 'FGA_away', 'REB_away', 'TOV_away', 'PLUS_MINUS_away', 'FG_PCT_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'PTS_away': 'pts', 'FGA_away': 'fga', 'REB_away': 'reb', 'TOV_away': 'tov', 'PLUS_MINUS_away': 'pm', 'FG_PCT_away': 'fg'})
    flat = pd.concat([h, a], ignore_index=True).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    
    for col in ['pts', 'fga', 'reb', 'tov', 'pm', 'fg']:
        flat[f'r_{col}'] = flat.groupby('id')[col].transform(lambda x: x.shift(1).rolling(10).mean())
    
    # Agents
    flat['is_bounceback'] = (flat.groupby('id')['pm'].transform(lambda x: x.shift(1)) < -20).astype(int)
    flat['rest'] = flat.groupby('id')['date'].diff().dt.days
    flat['is_b2b'] = (flat['rest'] == 1).astype(int)
    
    flat['date_str'] = flat['date'].astype(str)
    cols = ['date_str', 'id', 'r_pm', 'r_fg', 'r_reb', 'r_tov', 'is_bounceback', 'is_b2b']
    flat_signals = flat[cols].copy()
    merged['date_str'] = merged['GAME_DATE_home'].astype(str)
    merged = merged.merge(flat_signals, left_on=['date_str', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['id']).rename(columns={c: f'h_{c}' for c in cols[2:]})
    merged = merged.merge(flat_signals, left_on=['date_str', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['id']).rename(columns={c: f'a_{c}' for c in cols[2:]})
    
    # 3. Hybrid Targets
    merged['TARGET_ML'] = (merged['PLUS_MINUS_home'] > 0).astype(int)
    merged['TARGET_SPREAD'] = (merged['PLUS_MINUS_home'] + merged['SPREAD_LINE'] > 0).astype(int)
    
    # 4. Features
    features = ['SPREAD_LINE', 'h_r_pm', 'a_r_pm', 'h_r_fg', 'a_r_fg', 'h_r_reb', 'a_r_reb', 'h_is_bounceback', 'a_is_bounceback', 'h_is_b2b', 'a_is_b2b']
    clean = merged.dropna(subset=features + ['TARGET_ML', 'TARGET_SPREAD']).sort_values('GAME_DATE_home')
    
    # 5. Strict Split
    audit_start = pd.to_datetime('2024-03-05')
    train_df = clean[clean['GAME_DATE_dt'] < audit_start].copy()
    holdout_df = clean[clean['GAME_DATE_dt'] >= audit_start].copy()
    
    # Time Decay
    max_train = train_df['GAME_DATE_dt'].max()
    train_df['weight'] = np.exp(-(max_train - train_df['GAME_DATE_dt']).dt.days / 365)
    
    # 6. Train the Hybrid (Multi-tasking logic)
    print("Training Super-Hybrid Engine...")
    params = {'n_estimators': 500, 'max_depth': 4, 'learning_rate': 0.05, 'random_state': 42}
    
    # Branch A: Moneyline
    ml_model = xgb.XGBClassifier(**params)
    ml_model.fit(train_df[features], train_df['TARGET_ML'], sample_weight=train_df['weight'])
    
    # Branch B: Spread
    spread_model = xgb.XGBClassifier(**params)
    spread_model.fit(train_df[features], train_df['TARGET_SPREAD'], sample_weight=train_df['weight'])
    
    # 7. Final Audit
    ml_probs = ml_model.predict_proba(holdout_df[features])[:, 1]
    spread_probs = spread_model.predict_proba(holdout_df[features])[:, 1]
    
    print(f"\n--- SUPER-HYBRID V15: HOLDOUT PERFORMANCE ---")
    print(f"ML Precision (>70%): {precision_score(holdout_df['TARGET_ML'][ml_probs > 0.7], np.ones(sum(ml_probs > 0.7))):.2%}")
    print(f"Spread Precision (>65%): {precision_score(holdout_df['TARGET_SPREAD'][spread_probs > 0.65], np.ones(sum(spread_probs > 0.65))):.2%}")
    
    # Save
    with open("projects/nba_betting/models/master_brain_v15_hybrid.pkl", "wb") as f:
        pickle.dump({
            'ml_model': ml_model, 
            'spread_model': spread_model, 
            'features': features, 
            'version': '15.0-SuperHybrid'
        }, f)
    print("\nSUCCESS: V15 Super-Hybrid saved.")

if __name__ == "__main__":
    build_super_hybrid_v15()
