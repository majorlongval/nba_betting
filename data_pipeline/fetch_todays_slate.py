from nba_api.stats.endpoints import scoreboardv2
import pandas as pd
from datetime import datetime

def get_slate():
    import sys
    if "--tomorrow" in sys.argv:
        from datetime import timedelta
        target_date = (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d')
    else:
        target_date = datetime.now().strftime('%Y-%m-%d')
    print(f"Fetching NBA Slate for {target_date}...")
    
    try:
        board = scoreboardv2.ScoreboardV2(game_date=target_date)
        games = board.game_header.get_data_frame()
        
        if games.empty:
            print("No games found.")
            return

        summary = games[['GAME_ID', 'HOME_TEAM_ID', 'VISITOR_TEAM_ID']]
        
        # Get Team Names (optional, mapping ids)
        # For now just print IDs or verify we got data
        print(f"Found {len(games)} games.")
        for _, row in summary.iterrows():
            print(f"Game {row['GAME_ID']}: {row['VISITOR_TEAM_ID']} @ {row['HOME_TEAM_ID']}")
            
    except Exception as e:
        print(f"Error fetching slate: {e}")

if __name__ == "__main__":
    get_slate()
