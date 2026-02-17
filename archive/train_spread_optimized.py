import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score

def merge_and_train_spread_optimizer():
    print("--- 🧠 NBA WAR ROOM: SPREAD SNIPER Pass 6 (Final Calibration) ---")
    
    # 1. Load Data
    stats = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    odds = pd.read_csv("projects/nba_betting/data/historical_odds.csv")
    stats['GAME_DATE_home'] = pd.to_datetime(stats['GAME_DATE_home'])
    stats['GAME_DATE_away'] = pd.to_datetime(stats['GAME_DATE_away'])
    odds['game_date'] = pd.to_datetime(odds['game_date'])
    
    # 2. Advanced Rolling Signals
    h = stats[['GAME_DATE_home', 'TEAM_ID_home', 'PTS_home', 'FGA_home', 'REB_home', 'PLUS_MINUS_home', 'FT_PCT_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id', 'PTS_home': 'pts', 'FGA_home': 'fga', 'REB_home': 'reb', 'PLUS_MINUS_home': 'pm', 'FT_PCT_home': 'ft'})
    a = stats[['GAME_DATE_away', 'TEAM_ID_away', 'PTS_away', 'FGA_away', 'REB_away', 'PLUS_MINUS_away', 'FT_PCT_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'PTS_away': 'pts', 'FGA_away': 'fga', 'REB_away': 'reb', 'PLUS_MINUS_away': 'pm', 'FT_PCT_away': 'ft'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    
    flat['r_pm_10'] = flat.groupby('id')['pm'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['r_ft_10'] = flat.groupby('id')['ft'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['r_reb_10'] = flat.groupby('id')['reb'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['r_pts_10'] = flat.groupby('id')['pts'].transform(lambda x: x.shift(1).rolling(10).mean())
    
    stats = stats.merge(flat[['date', 'id', 'r_pm_10', 'r_ft_10', 'r_reb_10', 'r_pts_10']], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date', 'id'], how='left').drop(columns=['date', 'id']).rename(columns={'r_pm_10': 'h_pm', 'r_ft_10': 'h_ft', 'r_reb_10': 'h_reb', 'r_pts_10': 'h_pts'})
    stats = stats.merge(flat[['date', 'id', 'r_pm_10', 'r_ft_10', 'r_reb_10', 'r_pts_10']], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date', 'id'], how='left').drop(columns=['date', 'id']).rename(columns={'r_pm_10': 'a_pm', 'r_ft_10': 'a_ft', 'r_reb_10': 'a_reb', 'r_pts_10': 'a_pts'})
    
    # 3. Merge Odds
    stats['TEAM_ABBREVIATION_home'] = stats['TEAM_ABBREVIATION_home'].replace({'GSW': 'GS', 'NOP': 'NO', 'PHX': 'PHO'})
    odds['home_team_abbrev'] = odds['home_team_abbrev'].replace({'GSW': 'GS', 'NOP': 'NO', 'PHX': 'PHO'})
    merged = stats.merge(odds[['game_date', 'home_team_abbrev', 'line']], left_on=['GAME_DATE_home', 'TEAM_ABBREVIATION_home'], right_on=['game_date', 'home_team_abbrev'], how='inner')
    
    # 4. Target & Signals
    merged['TARGET_COVER'] = (merged['PLUS_MINUS_home'] + merged['line'] > 0).astype(int)
    merged['math_edge'] = (merged['h_pm'] - merged['a_pm']) + merged['line']
    merged['ft_diff'] = merged['h_ft'] - merged['a_ft']
    merged['reb_diff'] = merged['h_reb'] - merged['a_reb']
    merged['pts_diff'] = merged['h_pts'] - merged['a_pts']
    
    features = ['line', 'math_edge', 'ft_diff', 'reb_diff', 'pts_diff']
    merged = merged.dropna(subset=features)
    
    # 5. Train Final RF
    test_df = merged.iloc[-1000:].copy()
    train_df = merged.iloc[:-1000]
    
    rf = RandomForestClassifier(n_estimators=1000, max_depth=6, random_state=42)
    rf.fit(train_df[features], train_df['TARGET_COVER'])
    
    probs = rf.predict_proba(test_df[features])[:, 1]
    
    print(f"\n{'THRESHOLD':<10} | {'PRECISION':<10} | {'BETS'} | {'GROWTH ($5/bet)'}")
    print("-" * 55)
    
    odds_val = 1.91
    for t in [0.50, 0.51, 0.52, 0.53, 0.54]:
        cash = 100.0
        bets = 0
        wins = 0
        for i, p in enumerate(probs):
            if p > t:
                bets += 1
                cash -= 5.0
                if test_df.iloc[i]['TARGET_COVER'] == 1:
                    cash += (5.0 * odds_val)
                    wins += 1
        prec = wins / bets if bets > 0 else 0
        print(f"{t:>9.0%} | {prec:>9.2%} | {bets:>4} | ${cash:>10.2f}")
    
    # Save the winner
    with open("projects/nba_betting/models/nba_spread_brain_final.pkl", "wb") as f:
        pickle.dump({'model': rf, 'features': features}, f)

if __name__ == "__main__":
    merge_and_train_spread_optimizer()
