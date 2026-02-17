import pandas as pd
import numpy as np
import os

def run_bounceback_audit():
    print("--- 😡 EXPERIMENT: EMBARRASSMENT BOUNCE-BACK ---")
    
    path = "projects/nba_betting/data/merged_stats_odds.csv"
    if not os.path.exists(path): return

    df = pd.read_csv(path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    
    # We need to track teams linearly.
    # The merged file is HOME centric. We need to look at raw data to get full history.
    # Actually, let's use raw data for the sequence, then match to odds for the result.
    
    raw_path = "projects/nba_betting/data/raw_games_2015_2024.csv"
    raw = pd.read_csv(raw_path)
    raw['GAME_DATE'] = pd.to_datetime(raw['GAME_DATE'])
    raw = raw.sort_values(['TEAM_ID', 'GAME_DATE'])
    
    # Calculate Previous Margin
    raw['PREV_MARGIN'] = raw.groupby('TEAM_ID')['PLUS_MINUS'].shift(1)
    
    # Identify Embarrassment
    # Loss by 25+
    raw['IS_EMBARRASSED'] = raw['PREV_MARGIN'] <= -25
    
    # We need to know if they covered the CURRENT game.
    # We need to merge this back to the ODDS file to get the spread.
    # Key: GAME_DATE, TEAM_ID
    
    # Odds file only has HOME team ID.
    # So we can only test this when the Embarrassed team is playing AT HOME?
    # Or we can reconstruct the odds.
    
    # Let's focus on HOME teams for simplicity first (as we have the spread for them).
    # If the Home Team was embarrassed last game, do they cover today?
    
    merged = df.merge(raw[['GAME_DATE', 'TEAM_ID', 'IS_EMBARRASSED']], on=['GAME_DATE', 'TEAM_ID'], how='inner')
    
    # Filter: Home Team was Embarrassed
    candidates = merged[merged['IS_EMBARRASSED'] == True]
    
    # Check Cover
    # Home Cover: PLUS_MINUS + SPREAD > 0
    wins = (candidates['PLUS_MINUS'] + candidates['SPREAD_LINE'] > 0).sum()
    n = len(candidates)
    win_rate = wins / n
    roi = (win_rate * 0.91) - (1 - win_rate)
    
    print(f"\n[Scenario: Home Team coming off 25+ pt Loss]")
    print(f"Sample Size: {n}")
    print(f"Cover Rate: {win_rate:.2%}")
    print(f"ROI: {roi:+.2%}")
    
    # Append
    with open("projects/nba_betting/experiments/embarrassment_bounceback/REPORT.md", "a") as f:
        f.write(f"\n## 📊 Results (Home Teams Only)\n")
        f.write(f"*   **Sample Size:** {n}\n")
        f.write(f"*   **Win Rate:** {win_rate:.2%}\n")
        f.write(f"*   **ROI:** {roi:+.2%}\n")
        if roi > 0: f.write("✅ **VERDICT:** Edge Found.\n")
        else: f.write("❌ **VERDICT:** No Edge.\n")

if __name__ == "__main__":
    run_bounceback_audit()
