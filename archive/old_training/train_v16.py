import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
from sklearn.metrics import precision_score
import os

def build_tiered_commander_v16():
    print("--- 🧠 TRAINING MASTER BRAIN V16: THE TIERED COMMANDER ---")
    
    # 1. Load Tier 1 & 2
    with open('projects/nba_betting/models/master_brain_v15_hybrid.pkl', 'rb') as f:
        v15 = pickle.load(f)
    with open('projects/nba_betting/models/master_brain_v14_committee.pkl', 'rb') as f:
        v14 = pickle.load(f)
        
    # 2. Re-calculate EVERYTHING from the source logs to avoid column mismatches
    df_raw = pd.read_csv("projects/nba_betting/data/raw_games_2015_2024.csv")
    df_raw['GAME_DATE_dt'] = pd.to_datetime(df_raw['GAME_DATE'])
    df_raw = df_raw.sort_values(['TEAM_ID', 'GAME_DATE_dt'])
    
    for col in ['PTS', 'FGA', 'FTA', 'TOV', 'FG_PCT', 'PLUS_MINUS', 'REB']:
        df_raw[f'r_{col}'] = df_raw.groupby('TEAM_ID')[col].transform(lambda x: x.shift(1).rolling(10).mean())
    
    df_raw['is_b2b'] = (df_raw.groupby('TEAM_ID')['GAME_DATE_dt'].diff().dt.days == 1).astype(int)
    df_raw['is_bounceback'] = (df_raw.groupby('TEAM_ID')['PLUS_MINUS'].shift(1) < -20).astype(int)
    
    # Pair games
    df_raw['is_home'] = df_raw['MATCHUP'].str.contains('vs.')
    home = df_raw[df_raw['is_home']].copy()
    away = df_raw[~df_raw['is_home']].copy()
    merged = home.merge(away, on='GAME_ID', suffixes=('_h', '_a'))
    
    # Odds
    hist_odds = pd.read_csv("projects/nba_betting/data/historical_odds.csv")
    hist_odds['GAME_DATE_dt'] = pd.to_datetime(hist_odds['game_date'])
    df = merged.merge(hist_odds[['GAME_DATE_dt', 'home_team_abbrev', 'game_over_under', 'line']], 
                     left_on=['GAME_DATE_dt_h', 'TEAM_ABBREVIATION_h'], 
                     right_on=['GAME_DATE_dt', 'home_team_abbrev'], 
                     how='inner')
    
    # Mapping for Tier 1 (ML)
    df['SPREAD_LINE'] = df['line']
    df['h_r_pm'] = df['r_PLUS_MINUS_h']
    df['a_r_pm'] = df['r_PLUS_MINUS_a']
    df['h_r_fg'] = df['r_FG_PCT_h']
    df['a_r_fg'] = df['r_FG_PCT_a']
    df['h_r_reb'] = df['r_REB_h']
    df['a_r_reb'] = df['r_REB_a']
    df['h_is_bounceback'] = df['is_bounceback_h']
    df['a_is_bounceback'] = df['is_bounceback_a']
    df['h_is_b2b'] = df['is_b2b_h']
    df['a_is_b2b'] = df['is_b2b_a']
    
    v15_feats = ['SPREAD_LINE', 'h_r_pm', 'a_r_pm', 'h_r_fg', 'a_r_fg', 'h_r_reb', 'a_r_reb', 'h_is_bounceback', 'a_is_bounceback', 'h_is_b2b', 'a_is_b2b']
    df = df.dropna(subset=v15_feats)
    df['ml_prob'] = v15['ml_model'].predict_proba(df[v15_feats])[:, 1]
    
    # Mapping for Tier 2 (Spread)
    df['math_edge'] = (df['h_r_pm'] - df['a_r_pm']) + 2.5
    df['eff_diff'] = df['h_r_fg'] - df['a_r_fg']
    df['reb_diff'] = df['h_r_reb'] - df['a_r_reb']
    df['bounceback_sum'] = df['h_is_bounceback'] + df['a_is_bounceback']
    
    v14_feats = ['SPREAD_LINE', 'math_edge', 'ml_prob', 'eff_diff', 'reb_diff', 'bounceback_sum']
    df['spread_conf'] = v14['model'].predict_proba(df[v14_feats])[:, 1]
    
    # Tier 3 (Totals)
    df['total_proj_pts'] = df['r_PTS_h'] + df['r_PTS_a']
    df['h_poss'] = df['r_FGA_h'] + 0.44 * df['r_FTA_h'] + df['r_TOV_h']
    df['a_poss'] = df['r_FGA_a'] + 0.44 * df['r_FTA_a'] + df['r_TOV_a']
    df['pace_sum'] = df['h_poss'] + df['a_poss']
    
    df['ACTUAL_TOTAL'] = df['PTS_h'] + df['PTS_a']
    df['TARGET_OVER'] = (df['ACTUAL_TOTAL'] > df['game_over_under']).astype(int)
    
    features = ['game_over_under', 'ml_prob', 'spread_conf', 'total_proj_pts', 'pace_sum', 'eff_diff']
    clean = df.dropna(subset=features + ['TARGET_OVER']).sort_values('GAME_DATE_dt')
    
    # Split & Train
    audit_start = pd.to_datetime('2024-03-05')
    train_df = clean[clean['GAME_DATE_dt'] < audit_start].copy()
    holdout_df = clean[clean['GAME_DATE_dt'] >= audit_start].copy()
    
    max_train = train_df['GAME_DATE_dt'].max()
    train_df['weight'] = np.exp(-(max_train - train_df['GAME_DATE_dt']).dt.days / 365)
    
    print(f"Training Tier 3 on {len(train_df)} games...")
    model = xgb.XGBClassifier(n_estimators=500, max_depth=4, learning_rate=0.05, random_state=42)
    model.fit(train_df[features], train_df['TARGET_OVER'], sample_weight=train_df['weight'])
    
    # Audit
    probs = model.predict_proba(holdout_df[features])[:, 1]
    print(f"\n--- TIERED COMMANDER V16: HOLDOUT PERFORMANCE ---")
    for t in [0.52, 0.55, 0.60]:
        o_mask = (probs > t)
        u_mask = (probs < (1-t))
        o_prec = precision_score(holdout_df['TARGET_OVER'][o_mask], np.ones(sum(o_mask))) if sum(o_mask) > 0 else 0
        u_prec = precision_score(1-holdout_df['TARGET_OVER'][u_mask], np.ones(sum(u_mask))) if sum(u_mask) > 0 else 0
        print(f"Conf {t:>4.0%} | Over: {o_prec:>7.1%} | Under: {u_prec:>7.1%} | Vol: {sum(o_mask)+sum(u_mask)}")

    with open("projects/nba_betting/models/totals_commander_v16.pkl", "wb") as f:
        pickle.dump({'model': model, 'features': features, 'version': '16.0-Tiered'}, f)

if __name__ == "__main__":
    build_tiered_commander_v16()
