import pandas as pd
import numpy as np
import pickle

def investigate_leak():
    print("--- 🔍 EMERGENCY LEAK INVESTIGATION ---")
    data_path = "projects/nba_betting/data/dual_sided_historical.csv"
    odds_path = "projects/nba_betting/data/merged_stats_odds.csv"
    
    df = pd.read_csv(data_path)
    odds_df = pd.read_csv(odds_path)
    
    # Merge exactly how the model does
    df['GAME_DATE_dt'] = pd.to_datetime(df['GAME_DATE_home'])
    odds_df['GAME_DATE_dt'] = pd.to_datetime(odds_df['GAME_DATE'])
    merged = df.merge(odds_df[['GAME_DATE_dt', 'TEAM_ID', 'SPREAD_LINE', 'PLUS_MINUS']], 
                 left_on=['GAME_DATE_dt', 'TEAM_ID_home'], right_on=['GAME_DATE_dt', 'TEAM_ID'], how='inner', suffixes=('', '_odds'))
    
    # Check correlation between SPREAD_LINE and actual game margin (PLUS_MINUS_home)
    # Note: PLUS_MINUS_home is (Home - Away). 
    # If SPREAD_LINE is the bookie line, correlation should be significant but not 1.0.
    # If SPREAD_LINE is the true spread (result), correlation will be 1.0 or -1.0.
    
    corr = merged['SPREAD_LINE'].corr(merged['PLUS_MINUS_home'])
    print(f"Correlation (SPREAD_LINE vs ACTUAL MARGIN): {corr:.4f}")
    
    if abs(corr) > 0.95:
        print("🚨 CONFIRMED LEAK: SPREAD_LINE is the game result!")
    else:
        print("✅ CLEAN: SPREAD_LINE appears to be a legitimate market line.")

    # Check for direct matches
    matches = (merged['SPREAD_LINE'] == -merged['PLUS_MINUS_home']).sum()
    print(f"Direct matches (Line == -Margin): {matches}/{len(merged)}")

if __name__ == "__main__":
    investigate_leak()
