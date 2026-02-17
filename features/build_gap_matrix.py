import pandas as pd
import numpy as np
import time
from nba_api.stats.endpoints import leaguegamelog

def build_star_gap_matrix(season):
    print(f"\n--- 🏭 BUILDING STAR GAP MATRIX: {season} ---")
    
    # 1. Fetch ALL Player Game Logs for the Season
    # This is ONE big API call.
    try:
        log = leaguegamelog.LeagueGameLog(season=season, player_or_team_abbreviation='P')
        df = log.get_data_frames()[0]
    except Exception as e:
        print(f"API Error: {e}")
        return None

    # Columns: 'PLAYER_ID', 'PLAYER_NAME', 'TEAM_ID', 'GAME_ID', 'PTS', 'MIN', 'GP'
    # 2. Get Season PPG/MPG for Value
    player_stats = df.groupby(['PLAYER_ID', 'PLAYER_NAME', 'TEAM_ID']).agg({
        'PTS': 'mean',
        'MIN': 'mean',
        'GAME_ID': 'count'
    }).rename(columns={'PTS': 'PPG', 'MIN': 'MPG', 'GAME_ID': 'GP'}).reset_index()
    
    # 3. For each TEAM, identify the "Stars" (Top 5 by MPG)
    teams = player_stats['TEAM_ID'].unique()
    star_map = {}
    for tid in teams:
        stars = player_stats[player_stats['TEAM_ID'] == tid].sort_values('MPG', ascending=False).head(5)
        star_map[tid] = stars[['PLAYER_ID', 'PPG']].to_dict('records')
        
    # 4. Construct Game-Level Star Gap
    # Get all Game IDs
    games = df[['GAME_ID', 'TEAM_ID']].drop_duplicates()
    
    results = []
    for _, game in games.iterrows():
        gid = game['GAME_ID']
        tid = game['TEAM_ID']
        
        # Who actually played for this team in this game
        played_in_game = df[(df['GAME_ID'] == gid) & (df['TEAM_ID'] == tid)]['PLAYER_ID'].tolist()
        
        # Check against stars
        gap = 0
        missing_names = []
        for s in star_map[tid]:
            if s['PLAYER_ID'] not in played_in_game:
                gap += s['PPG']
                # find name
                name = player_stats[player_stats['PLAYER_ID'] == s['PLAYER_ID']]['PLAYER_NAME'].iloc[0]
                missing_names.append(name)
        
        results.append({'GAME_ID': gid, 'TEAM_ID': tid, 'star_gap': round(gap, 2)})

    return pd.DataFrame(results)

if __name__ == "__main__":
    # Test on 2024-25
    matrix = build_star_gap_matrix('2024-25')
    if matrix is not None:
        print("\nSample Gaps:")
        print(matrix.head())
        matrix.to_csv("projects/nba_betting/data/star_gaps_2024.csv", index=False)
