import pandas as pd
import numpy as np
import os

def build_deep_memory_dataset():
    print("\n--- 🏗️ BUILDING DEEP MEMORY DATASET (2014-2025) ---")
    
    raw_path = "projects/nba_betting/data/raw_games_2015_2024.csv"
    current_path = "projects/nba_betting/data/dual_sided_historical.csv"
    
    # 1. Load Raw Single-Sided Data
    raw_df = pd.read_csv(raw_path)
    raw_df['GAME_DATE'] = pd.to_datetime(raw_df['GAME_DATE'])
    
    # 2. Convert to Dual-Sided
    # Split into Home and Away based on MATCHUP string (contains 'vs.' or '@')
    raw_df['Is_Home'] = raw_df['MATCHUP'].str.contains('vs.')
    
    home_games = raw_df[raw_df['Is_Home']].copy()
    away_games = raw_df[~raw_df['Is_Home']].copy()
    
    # Merge on GAME_ID
    dual_df = home_games.merge(
        away_games, 
        on='GAME_ID', 
        suffixes=('_home', '_away')
    )
    
    # Standardize column names to match dual_sided_historical.csv
    # existing keys: SEASON_ID_home, TEAM_ID_home, ...
    
    print(f"Created {len(dual_df)} dual-sided games from raw history.")
    
    # 3. Handle Current 2024-25 Season (if missing from raw)
    # The current dual_sided_historical.csv might have more recent games
    hist_df = pd.read_csv(current_path)
    hist_df['GAME_DATE_home'] = pd.to_datetime(hist_df['GAME_DATE_home'])
    
    # Concat and remove duplicates
    master_df = pd.concat([dual_df, hist_df]).drop_duplicates(subset=['GAME_ID'])
    master_df = master_df.sort_values('GAME_DATE_home')
    
    out_path = "projects/nba_betting/data/dual_sided_2014_2025.csv"
    master_df.to_csv(out_path, index=False)
    
    print(f"✅ SUCCESS: Deep Memory Dataset saved to {out_path}")
    print(f"Total History Size: {len(master_df)} games")
    
    # Show season counts
    print("\nSeason Breakdown:")
    print(master_df['SEASON_ID_home'].value_counts().sort_index())

if __name__ == "__main__":
    build_deep_memory_dataset()
