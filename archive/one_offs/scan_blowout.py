import pandas as pd
from nba_api.stats.endpoints import scoreboardv2, leaguegamefinder
import numpy as np

def scan_blowout_hangover():
    print("--- 🤕 LIVE SCAN: BLOWOUT HANGOVER (FEB 3) ---")
    
    # 1. Get Previous Games
    finder = leaguegamefinder.LeagueGameFinder(season_type_nullable='Regular Season', league_id_nullable='00')
    games_all = finder.get_data_frames()[0]
    games_all['GAME_DATE'] = pd.to_datetime(games_all['GAME_DATE'])
    
    # Sort by date
    games_all = games_all.sort_values(['TEAM_ID', 'GAME_DATE'])
    
    # Get Last Game Margin for every team
    last_games = games_all.groupby('TEAM_ID').tail(1).set_index('TEAM_ID')
    
    # 2. Get Tonight's Slate
    target_date = "2026-02-03"
    board = scoreboardv2.ScoreboardV2(game_date=target_date)
    schedule = board.game_header.get_data_frame()
    
    print(f"{'MATCHUP':<35} | {'LAST MARGIN':<12} | {'VERDICT'}")
    print("-" * 75)
    
    for _, row in schedule.iterrows():
        h_id = row['HOME_TEAM_ID']
        a_id = row['VISITOR_TEAM_ID']
        
        if h_id not in last_games.index or a_id not in last_games.index:
            continue
            
        h_last = last_games.loc[h_id]
        a_last = last_games.loc[a_id]
        
        # Check Home Hangover (Won by 20+)
        if h_last['PLUS_MINUS'] >= 20:
            print(f"H: {h_id} vs {a_id:<26} | +{h_last['PLUS_MINUS']:.0f} (Home)  | 📉 FADE HOME (Hangover Risk)")
            
        # Check Away Momentum (Won by 20+)
        if a_last['PLUS_MINUS'] >= 20:
            print(f"A: {a_id} @ {h_id:<26}  | +{a_last['PLUS_MINUS']:.0f} (Away)  | 🔥 FOLLOW AWAY (Road Dominance)")

if __name__ == "__main__":
    scan_blowout_hangover()
