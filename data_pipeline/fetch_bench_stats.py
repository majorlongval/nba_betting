import pandas as pd
from nba_api.stats.endpoints import boxscoretraditionalv2
import time
import os

def fetch_bench_data():
    print("--- 🏀 FETCHING BENCH STATS (3 SEASONS) ---")
    
    # 1. Get Game IDs from our existing CSV
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    game_ids = df['GAME_ID'].unique()
    
    output_file = "projects/nba_betting/data/bench_stats_raw.csv"
    
    # Load existing to avoid redundant calls
    if os.path.exists(output_file):
        existing = pd.read_csv(output_file)
        processed_ids = existing['GAME_ID'].unique()
        print(f"Skipping {len(processed_ids)} already processed games.")
    else:
        existing = pd.DataFrame()
        processed_ids = []

    new_data = []
    count = 0
    for gid in game_ids:
        if str(gid) in processed_ids or gid in processed_ids:
            continue
            
        try:
            # Force GID to 10 digits
            gid_str = str(gid).zfill(10)
            
            # The Traditional Boxscore has a 'TEAM_STATS' table that contains BENCH stats
            # Actually, the 'PlayerStats' table has a 'START_POSITION' col. 
            # If empty, they are bench.
            
            box = boxscoretraditionalv2.BoxScoreTraditionalV2(game_id=gid_str)
            player_stats = box.get_data_frames()[0]
            
            # Group by Team and is_starter
            player_stats['is_starter'] = player_stats['START_POSITION'].astype(str).str.strip() != ""
            
            summary = player_stats.groupby(['TEAM_ID', 'is_starter']).agg({
                'PTS': 'sum',
                'REB': 'sum',
                'AST': 'sum',
                'PLUS_MINUS': 'sum'
            }).reset_index()
            
            summary['GAME_ID'] = gid
            new_data.append(summary)
            
            count += 1
            if count % 10 == 0:
                print(f"Fetched {count} games...")
                # Intermediate save
                pd.concat([existing] + new_data).to_csv(output_file, index=False)
                time.sleep(0.6) # Anti-ban
                
        except Exception as e:
            print(f"Error on {gid}: {e}")
            time.sleep(2)

    if new_data:
        final_df = pd.concat([existing] + new_data)
        final_df.to_csv(output_file, index=False)
        print(f"✅ Success! Bench stats saved to {output_file}")

if __name__ == "__main__":
    fetch_bench_data()
