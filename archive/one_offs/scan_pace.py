import pandas as pd
from nba_api.stats.endpoints import scoreboardv2
import numpy as np

def scan_pace_mismatch():
    print("--- 🏎️ LIVE SCAN: PACE MISMATCH (FEB 3) ---")
    
    # 1. Load Data for Pace Stats
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    
    h = df[['GAME_DATE_home', 'TEAM_ID_home', 'FGA_home', 'FTA_home', 'TOV_home', 'OREB_home']].rename(columns={'GAME_DATE_home':'date', 'TEAM_ID_home':'id', 'FGA_home':'fga', 'FTA_home':'fta', 'TOV_home':'tov', 'OREB_home':'oreb'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away', 'FGA_away', 'FTA_away', 'TOV_away', 'OREB_away']].rename(columns={'GAME_DATE_away':'date', 'TEAM_ID_away':'id', 'FGA_away':'fga', 'FTA_away':'fta', 'TOV_away':'tov', 'OREB_away':'oreb'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    
    flat['poss'] = flat['fga'] + 0.44*flat['fta'] - flat['oreb'] + flat['tov']
    flat['r_pace'] = flat.groupby('id')['poss'].transform(lambda x: x.shift(1).rolling(10).mean())
    
    latest_pace = flat.sort_values('date').groupby('id')['r_pace'].last()
    
    # 2. Scan Tonight
    target_date = "2026-02-03"
    board = scoreboardv2.ScoreboardV2(game_date=target_date)
    games = board.game_header.get_data_frame()
    
    print(f"{'MATCHUP':<35} | {'PACE DIFF':<10} | {'VERDICT'}")
    print("-" * 65)
    
    for _, game in games.iterrows():
        h_id = game['HOME_TEAM_ID']
        a_id = game['VISITOR_TEAM_ID']
        
        if h_id not in latest_pace or a_id not in latest_pace:
            continue
            
        h_pace = latest_pace[h_id]
        a_pace = latest_pace[a_id]
        diff = h_pace - a_pace
        
        # Check logic: Fast Fav vs Slow Dog
        # We need to know who is favorite.
        # Heuristic: Home usually favorite.
        # If Home is Fast (+diff) and Favorite -> PLAY
        # If Away is Fast (-diff) and Favorite -> PLAY
        
        verdict = ""
        if diff > 3.0:
            verdict = "HOME FAST (Lean Cover if Fav)"
        elif diff < -3.0:
            verdict = "AWAY FAST (Lean Cover if Fav)"
            
        if verdict:
            print(f"{a_id} @ {h_id:<23} | {diff:+.1f}      | {verdict}")

if __name__ == "__main__":
    scan_pace_mismatch()
