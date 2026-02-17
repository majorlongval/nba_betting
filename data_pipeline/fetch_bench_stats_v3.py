from nba_api.stats.endpoints import boxscoretraditionalv3
import pandas as pd
import time
import os
import csv

def fetch_bench_data():
    LIMIT = 50 # Lowered to 50 to avoid SIGKILL
    print(f"--- 🏀 FETCHING BENCH STATS (V3 - SURVIVOR MODE: {LIMIT} GAMES) ---")
    
    hist_path = "projects/nba_betting/data/dual_sided_historical.csv"
    output_file = "projects/nba_betting/data/bench_stats_raw.csv"
    
    if not os.path.exists(hist_path):
        print(f"Error: {hist_path} not found.")
        return
        
    df_hist = pd.read_csv(hist_path, usecols=['GAME_ID'])
    game_ids = df_hist['GAME_ID'].unique().tolist()
    
    processed_ids = set()
    if os.path.exists(output_file):
        with open(output_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                processed_ids.add(int(row['GAME_ID']))
                
    print(f"Already processed: {len(processed_ids)} entries.")
    
    to_process = [gid for gid in game_ids if int(gid) not in processed_ids]
    print(f"Remaining games: {len(to_process)}")
    
    if not to_process:
        print("✅ All games processed!")
        return

    count = 0
    new_entries = []
    
    for gid in to_process:
        if count >= LIMIT:
            print(f"Reached per-run limit ({LIMIT}). Exiting for safety.")
            break
            
        gid_str = str(gid).zfill(10)
        try:
            box = boxscoretraditionalv3.BoxScoreTraditionalV3(game_id=gid_str)
            player_stats = box.get_data_frames()[0]
            
            # Starter logic
            player_stats['is_starter'] = player_stats['position'].astype(str).str.strip() != ""
            
            summary = player_stats.groupby(['teamId', 'is_starter']).agg({
                'points': 'sum',
                'reboundsTotal': 'sum',
                'assists': 'sum',
                'plusMinusPoints': 'sum'
            }).reset_index()
            
            summary.rename(columns={
                'points': 'PTS',
                'reboundsTotal': 'REB',
                'assists': 'AST',
                'plusMinusPoints': 'PLUS_MINUS',
                'teamId': 'TEAM_ID'
            }, inplace=True)
            
            summary['GAME_ID'] = gid
            new_entries.append(summary)
            
            count += 1
            if count % 10 == 0:
                print(f"Fetched {count}/{LIMIT}...")
                time.sleep(1.0)
                
        except Exception as e:
            print(f"Error on {gid}: {e}")
            if "403" in str(e) or "429" in str(e):
                print("Rate limited. Stopping batch.")
                break
            time.sleep(2)

    if new_entries:
        final_batch = pd.concat(new_entries)
        header = not os.path.exists(output_file)
        final_batch.to_csv(output_file, mode='a', index=False, header=header)
        print(f"✅ Saved {count} new games to {output_file}")

if __name__ == "__main__":
    fetch_bench_data()
