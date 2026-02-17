import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score

def validate_spread_holdout():
    print("--- 🧠 HOLDOUT AUDIT: SPREAD MODEL (2024-2025) ---")
    
    # 1. Load Data
    dual = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    odds = pd.read_csv("projects/nba_betting/data/merged_stats_odds.csv")
    
    # 2. Merge Spread into Dual Data
    # Odds file: GAME_DATE, TEAM_ID, SPREAD_LINE
    # Dual file: GAME_DATE_home, TEAM_ID_home, etc.
    
    # Prepare Odds for Merge
    odds['GAME_DATE'] = pd.to_datetime(odds['GAME_DATE']).dt.strftime('%Y-%m-%d')
    odds_subset = odds[['GAME_DATE', 'TEAM_ID', 'SPREAD_LINE']].drop_duplicates()
    
    # Merge for Home Team Spread
    dual['date_str'] = pd.to_datetime(dual['GAME_DATE_home']).dt.strftime('%Y-%m-%d')
    
    df = dual.merge(odds_subset, 
                    left_on=['date_str', 'TEAM_ID_home'], 
                    right_on=['GAME_DATE', 'TEAM_ID'], 
                    how='inner')
    
    print(f"Merged {len(df)} games with Spread Lines.")
    
    # 3. Feature Engineering (Strict Anti-Leakage)
    # We need rolling stats from the Dual file (which already has paired home/away stats)
    
    # Sort chronologically
    df['date'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('date')
    
    # Flatten to calculate rolling stats correctly
    h = df[['date', 'TEAM_ID_home', 'PTS_home', 'FGA_home', 'REB_home', 'TOV_home', 'PLUS_MINUS_home']].rename(columns={'TEAM_ID_home':'id', 'PTS_home':'pts', 'FGA_home':'fga', 'REB_home':'reb', 'TOV_home':'tov', 'PLUS_MINUS_home':'pm'})
    a = df[['date', 'TEAM_ID_away', 'PTS_away', 'FGA_away', 'REB_away', 'TOV_away', 'PLUS_MINUS_away']].rename(columns={'TEAM_ID_away':'id', 'PTS_away':'pts', 'FGA_away':'fga', 'REB_away':'reb', 'TOV_away':'tov', 'PLUS_MINUS_away':'pm'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    
    # Rolling Stats (Shift 1 to prevent leakage)
    flat['r_eff'] = (flat.groupby('id')['pts'].transform(lambda x: x.shift(1).rolling(10).mean()) / 
                     flat.groupby('id')['fga'].transform(lambda x: x.shift(1).rolling(10).mean()))
    flat['r_reb'] = flat.groupby('id')['reb'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['r_tov'] = flat.groupby('id')['tov'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['prev_pm'] = flat.groupby('id')['pm'].shift(1)
    flat['sig_hum'] = (flat['prev_pm'] < -20).astype(int)
    
    # Merge Rolling Stats back to Matchups
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    
    df = df.merge(flat[['date_str', 'id', 'r_eff', 'r_reb', 'r_tov', 'sig_hum']], left_on=['date_str', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').rename(columns={'r_eff':'h_eff', 'r_reb':'h_reb', 'r_tov':'h_tov', 'sig_hum':'h_hum'})
    df = df.merge(flat[['date_str', 'id', 'r_eff', 'r_reb', 'r_tov', 'sig_hum']], left_on=['date_str', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').rename(columns={'r_eff':'a_eff', 'r_reb':'a_reb', 'r_tov':'a_tov', 'sig_hum':'a_hum'})
    
    # Target: Home Cover
    df['TARGET_COVER'] = (df['PLUS_MINUS_home'] + df['SPREAD_LINE'] > 0).astype(int)
    
    features = ['h_eff', 'a_eff', 'h_reb', 'a_reb', 'h_tov', 'a_tov', 'h_hum', 'a_hum', 'SPREAD_LINE']
    df = df.dropna(subset=features)
    
    # 4. HOLDOUT SPLIT
    split_date = '2024-10-22'
    train_df = df[df['date'] < split_date]
    test_df = df[df['date'] >= split_date]
    
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")
    
    X_train = train_df[features]
    y_train = train_df['TARGET_COVER']
    X_test = test_df[features]
    y_test = test_df['TARGET_COVER']
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    nn = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
    nn.fit(X_train_scaled, y_train)
    
    probs = nn.predict_proba(X_test_scaled)[:, 1]
    test_df['prob_cover'] = probs
    
    print("\n[SPREAD ROI REPORT - 2024/25]")
    for t in [0.50, 0.524, 0.55]:
        home_bets = test_df[test_df['prob_cover'] > t]
        away_bets = test_df[test_df['prob_cover'] < (1-t)]
        
        wins = sum(home_bets['TARGET_COVER'] == 1) + sum(away_bets['TARGET_COVER'] == 0)
        losses = sum(home_bets['TARGET_COVER'] == 0) + sum(away_bets['TARGET_COVER'] == 1)
        total = wins + losses
        
        if total > 0:
            roi = ((wins * 0.91 - losses * 1.0) / total) * 100
            print(f"Conf > {t:.1%}: {total} Bets | {wins/total:.1%} Win Rate | ROI: {roi:+.2f}%")

if __name__ == "__main__":
    validate_spread_holdout()
