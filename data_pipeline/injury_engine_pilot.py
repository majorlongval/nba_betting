import pandas as pd
import numpy as np
import joblib
from nba_api.stats.endpoints import boxscoretraditionalv3, leaguegamefinder
import time
import os

def get_2024_missing_stars():
    print("\n--- 🏥 INJURY ENGINE: 2024-25 STAR GAP ANALYSIS ---")
    
    data_path = "projects/nba_betting/data/dual_sided_2014_2025.csv"
    df = pd.read_csv(data_path)
    df_2024 = df[df['SEASON_ID_home'] == 22024].copy()
    
    # 1. Get Season Player Stats (PPG and MPG)
    print("Fetching season player stats...")
    finder = leaguegamefinder.LeagueGameFinder(season_nullable='2024-25', league_id_nullable='00')
    player_games = finder.get_data_frames()[0]
    
    # Group by player to get season averages
    # Wait, LeagueGameFinder usually returns TEAM games. 
    # For player games, we need PlayerGameLog or similar.
    # Actually, we can get Team Roster and then Player Stats.
    
    # Shortcut: Use the 'bench_stats_raw.csv' if it has what we need?
    # No, let's use the API for a reliable baseline.
    from nba_api.stats.endpoints import leaguedashplayerstats
    ps = leaguedashplayerstats.LeagueDashPlayerStats(season='2024-25')
    player_stats = ps.get_data_frames()[0]
    
    # Key Metrics: 'PLAYER_ID', 'PLAYER_NAME', 'TEAM_ID', 'PTS', 'MIN', 'GP'
    player_stats['PPG'] = player_stats['PTS'] / player_stats['GP']
    player_stats['MPG'] = player_stats['MIN'] / player_stats['GP']
    
    print(f"Top Scorers in 2024-25:")
    print(player_stats.sort_values('PPG', ascending=False)[['PLAYER_NAME', 'PPG']].head(5))

    # 2. Process Games (Sample first 50 to see if it works)
    game_ids = df_2024['GAME_ID'].unique()[:50]
    
    results = []
    
    for gid in game_ids:
        print(f"Processing Game: {gid}")
        try:
            bs = boxscoretraditionalv3.BoxScoreTraditionalV3(game_id=gid)
            bs_df = bs.get_data_frames()[0]
            
            # Players who actually played (Minutes > 0)
            played_ids = bs_df[bs_df['minutes'].notna() & (bs_df['minutes'] != '')]['personId'].tolist()
            
            # For each team in the game, find who is missing
            h_id = df_2024[df_2024['GAME_ID'] == gid]['TEAM_ID_home'].iloc[0]
            a_id = df_2024[df_2024['GAME_ID'] == gid]['TEAM_ID_away'].iloc[0]
            
            def get_missing_value(team_id, played_list):
                # Core players: Top 5 by MPG on this team
                core = player_stats[player_stats['TEAM_ID'] == team_id].sort_values('MPG', ascending=False).head(5)
                missing = core[~core['PLAYER_ID'].isin(played_list)]
                return missing['PPG'].sum()

            h_gap = get_missing_value(h_id, played_ids)
            a_gap = get_missing_value(a_id, played_ids)
            
            results.append({'GAME_ID': gid, 'h_star_gap': h_gap, 'a_star_gap': a_gap})
            time.sleep(0.6) # Anti-rate limit
        except Exception as e:
            print(f"Error on {gid}: {e}")
            
    gap_df = pd.DataFrame(results)
    print("\nSample Star Gaps:")
    print(gap_df.head())
    
if __name__ == "__main__":
    get_2024_missing_stars()
