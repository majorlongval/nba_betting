import pandas as pd
import numpy as np

def build_pace_signal():
    print("--- 🏎️ AGENT: PACE MISMATCH HUNTER ---")
    
    # 1. Load Data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    odds = pd.read_csv("projects/nba_betting/data/merged_stats_odds.csv")
    
    # Flatten
    h = df[['GAME_DATE_home', 'TEAM_ID_home', 'FGA_home', 'FTA_home', 'TOV_home', 'OREB_home', 'PLUS_MINUS_home']].rename(columns={'GAME_DATE_home':'date', 'TEAM_ID_home':'id', 'FGA_home':'fga', 'FTA_home':'fta', 'TOV_home':'tov', 'OREB_home':'oreb', 'PLUS_MINUS_home':'pm'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away', 'FGA_away', 'FTA_away', 'TOV_away', 'OREB_away', 'PLUS_MINUS_away']].rename(columns={'GAME_DATE_away':'date', 'TEAM_ID_away':'id', 'FGA_away':'fga', 'FTA_away':'fta', 'TOV_away':'tov', 'OREB_away':'oreb', 'PLUS_MINUS_away':'pm'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    
    # Calculate PACE (Possessions per game)
    # Poss ≈ FGA + 0.44*FTA - OREB + TOV
    flat['poss'] = flat['fga'] + 0.44*flat['fta'] - flat['oreb'] + flat['tov']
    
    # Rolling Pace (Shift 1)
    flat['r_pace'] = flat.groupby('id')['poss'].transform(lambda x: x.shift(1).rolling(10).mean())
    
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    
    # Merge Back
    df['date_str'] = pd.to_datetime(df['GAME_DATE_home']).dt.strftime('%Y-%m-%d')
    df = df.merge(flat[['date_str', 'id', 'r_pace']], left_on=['date_str', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='inner').rename(columns={'r_pace':'h_pace'})
    df = df.merge(flat[['date_str', 'id', 'r_pace']], left_on=['date_str', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='inner').rename(columns={'r_pace':'a_pace'})
    
    # SIGNAL: PACE DIFFERENTIAL
    # High Positive = Home plays much faster
    df['sig_pace_diff'] = df['h_pace'] - df['a_pace']
    
    # Merge Odds
    odds['date_str'] = pd.to_datetime(odds['GAME_DATE']).dt.strftime('%Y-%m-%d')
    odds_subset = odds[['date_str', 'TEAM_ID', 'SPREAD_LINE']].drop_duplicates()
    
    audit_df = df.merge(odds_subset, left_on=['date_str', 'TEAM_ID_home'], right_on=['date_str', 'TEAM_ID'], how='inner')
    audit_df['cover'] = ((audit_df['PLUS_MINUS_home'] + audit_df['SPREAD_LINE']) > 0).astype(int)
    
    # AUDIT: Does Pace Mismatch help FAVORITES cover?
    # Filter for Favorites (Spread < -2)
    favs = audit_df[audit_df['SPREAD_LINE'] < -2].copy()
    
    # Bin by Pace Difference
    # Fast Favorite vs Slow Dog (Pace Diff > 3)
    fast_favs = favs[favs['sig_pace_diff'] > 3.0]
    
    # Slow Favorite vs Fast Dog (Pace Diff < -3)
    slow_favs = favs[favs['sig_pace_diff'] < -3.0]
    
    normal = favs[(favs['sig_pace_diff'] <= 3.0) & (favs['sig_pace_diff'] >= -3.0)]
    
    print(f"\n[AUDIT: PACE MISMATCH (Favorites > -2pts)]")
    print(f"Normal Pace Matchups: {len(normal)} games | Cover Rate: {normal['cover'].mean():.1%}")
    print(f"Fast Fav vs Slow Dog: {len(fast_favs)} games | Cover Rate: {fast_favs['cover'].mean():.1%}")
    print(f"Slow Fav vs Fast Dog: {len(slow_favs)} games | Cover Rate: {slow_favs['cover'].mean():.1%}")
    
    delta = fast_favs['cover'].mean() - normal['cover'].mean()
    print(f"🏎️ Speed Kills Edge: {delta:+.1%}")
    
    if abs(delta) > 0.02:
        print("✅ VALID SIGNAL: Pace mismatch impacts cover rate.")
    else:
        print("❌ WEAK SIGNAL.")

if __name__ == "__main__":
    build_pace_signal()
