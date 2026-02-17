import pandas as pd
import numpy as np
import pickle
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score
import os

def build_timedecay_brain_v11():
    print("--- 🧠 BUILDING MASTER BRAIN V11: TIME-DECAY EXPERIMENT ---")
    
    # 1. Load Data
    data_path = "projects/nba_betting/data/dual_sided_historical.csv"
    odds_df = pd.read_csv("projects/nba_betting/data/merged_stats_odds.csv")
    df = pd.read_csv(data_path)
    
    # Merge for Market Audit
    df['GAME_DATE_dt'] = pd.to_datetime(df['GAME_DATE_home'])
    odds_df['GAME_DATE_dt'] = pd.to_datetime(odds_df['GAME_DATE'])
    merged = df.merge(odds_df[['GAME_DATE_dt', 'TEAM_ID', 'SPREAD_LINE']], 
                 left_on=['GAME_DATE_dt', 'TEAM_ID_home'], right_on=['GAME_DATE_dt', 'TEAM_ID'], how='inner')
    
    # 2. Specialist Features (Standard V7 Stack Set)
    print("Engineering specialist signals...")
    h = merged[['GAME_DATE_home', 'TEAM_ID_home', 'PTS_home', 'REB_home', 'FG_PCT_home', 'TOV_home', 'PLUS_MINUS_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id', 'PTS_home': 'pts', 'REB_home': 'reb', 'FG_PCT_home': 'eff', 'TOV_home': 'tov', 'PLUS_MINUS_home': 'pm'})
    a = merged[['GAME_DATE_away', 'TEAM_ID_away', 'PTS_away', 'REB_away', 'FG_PCT_away', 'TOV_away', 'PLUS_MINUS_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'PTS_away': 'pts', 'REB_away': 'reb', 'FG_PCT_away': 'eff', 'TOV_away': 'tov', 'PLUS_MINUS_away': 'pm'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    
    for col in ['pts', 'reb', 'eff', 'tov', 'pm']:
        flat[f'r_{col}'] = flat.groupby('id')[col].transform(lambda x: x.shift(1).rolling(10).mean())
    
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    cols = ['date_str', 'id', 'r_pm', 'r_eff', 'r_reb', 'r_tov']
    merged = merged.merge(flat[cols], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={c: f'h_{c}' for c in cols[2:]})
    merged = merged.merge(flat[cols], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={c: f'a_{c}' for c in cols[2:]})
    
    merged['math_edge'] = (merged['h_r_pm'] - merged['a_r_pm']) + 2.5
    merged['eff_diff'] = merged['h_r_eff'] - merged['a_r_eff']
    merged['reb_diff'] = merged['h_r_reb'] - merged['a_r_reb']
    merged['tov_diff'] = merged['h_r_tov'] - merged['a_r_tov']
    
    merged['TARGET'] = (merged['PLUS_MINUS_home'] + merged['SPREAD_LINE'] > 0).astype(int)
    features = ['SPREAD_LINE', 'math_edge', 'eff_diff', 'reb_diff', 'tov_diff']
    df_clean = merged.dropna(subset=features + ['TARGET']).sort_values('GAME_DATE_home')
    
    # 3. TIME-DECAY WEIGHTING
    # Calculate days from start of dataset
    max_date = df_clean['GAME_DATE_dt'].max()
    df_clean['days_old'] = (max_date - df_clean['GAME_DATE_dt']).dt.days
    # Exponential decay weights
    df_clean['sample_weight'] = np.exp(-df_clean['days_old'] / 365) # Decay factor: 1 year
    
    # 4. Training (Last 20% holdout)
    split_idx = int(len(df_clean) * 0.8)
    train_df, test_df = df_clean.iloc[:split_idx], df_clean.iloc[split_idx:].copy()
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[features])
    X_test = scaler.transform(test_df[features])
    y_train, y_test = train_df['TARGET'], test_df['TARGET']
    weights_train = train_df['sample_weight']
    
    # Note: MLPClassifier doesn't support sample_weight directly in fit.
    # We switch to SGDClassifier (Logistic Regression) or use a custom trainer.
    # Let's try SGD with log loss.
    from sklearn.linear_model import SGDClassifier
    model = SGDClassifier(loss='log_loss', max_iter=2000, random_state=42)
    model.fit(X_train, y_train, sample_weight=weights_train)
    
    # 5. Audit
    probs = model.predict_proba(X_test)[:, 1]
    print(f"\n--- TIME-DECAY BRAIN (V11) AUDIT ---")
    print(f"{'THRESHOLD':<10} | {'PRECISION':<15} | {'BETS'}")
    print("-" * 45)
    
    results = []
    for t in [0.55, 0.60, 0.65, 0.70]:
        matches = (probs > t)
        if sum(matches) < 10: continue
        prec = precision_score(y_test[matches], np.ones(sum(matches)))
        print(f"{t:>9.0%} | {prec:>14.2%} | {sum(matches)}")
        results.append(prec)
        
    if results:
        print(f"\nExperiment #6 Check: Peak Precision is {max(results):.2%}")

if __name__ == "__main__":
    build_timedecay_brain_v11()
