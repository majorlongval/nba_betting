import pandas as pd
import numpy as np
import os

def run_mountain_audit():
    print("--- 🏔️ EXPERIMENT: MOUNTAIN AIR AUDIT ---")
    
    path = "projects/nba_betting/data/oddsData.csv"
    if not os.path.exists(path): return

    df = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['date'])
    df['spread'] = pd.to_numeric(df['spread'], errors='coerce')
    df = df.dropna(subset=['spread'])
    
    # Calculate Result (Home Cover)
    df['home_cover'] = (df['score'] - df['opponentScore'] + df['spread']) > 0
    
    # Calculate Rest for EVERY team linearly first
    df = df.sort_values(['team', 'date'])
    df['prev_date'] = df.groupby('team')['date'].shift(1)
    df['days_rest'] = (df['date'] - df['prev_date']).dt.days - 1
    
    # Filter: Home Games for DEN/UTA
    mountain_teams = ['Denver', 'Utah']
    
    # We need to find games where:
    # 1. Home Team is Mountain
    # 2. Away Team is on 0 days rest
    # The dataset has row per game per team.
    # We need to find the AWAY row to check their rest, then map it to the HOME row.
    
    # Let's create a lookup: GameID (Date+Teams) -> AwayRest
    # Since we don't have GameID, we match on Date + Opponent.
    
    # Get all rows where 'team' is the Visitor
    visitor_rows = df[df['home/visitor'] == '@'].copy()
    visitor_rows['join_key'] = visitor_rows['date'].astype(str) + "_" + visitor_rows['team']
    
    # Get all rows where 'team' is Home Mountain
    home_rows = df[(df['home/visitor'] == 'vs') & (df['team'].isin(mountain_teams))].copy()
    home_rows['join_key'] = home_rows['date'].astype(str) + "_" + home_rows['opponent']
    
    # Merge to get Visitor Rest onto Home Row
    merged = home_rows.merge(visitor_rows[['join_key', 'days_rest']], on='join_key', how='inner', suffixes=('', '_vis'))
    
    # Filter for Visitor Rest == 0
    target_games = merged[merged['days_rest_vis'] == 0]
    
    n = len(target_games)
    wins = target_games['home_cover'].sum()
    win_rate = wins / n
    roi = (win_rate * 0.91) - (1 - win_rate)
    
    print(f"\n[Scenario: Visitor on B2B @ Denver/Utah]")
    print(f"Sample Size: {n}")
    print(f"Home Cover Rate: {win_rate:.2%}")
    print(f"ROI: {roi:+.2%}")
    
    # Write Report
    with open("projects/nba_betting/experiments/mountain_air/REPORT.md", "a") as f:
        f.write(f"\n## 📊 Results (2008-2023)\n")
        f.write(f"*   **Sample Size:** {n}\n")
        f.write(f"*   **Win Rate:** {win_rate:.2%}\n")
        f.write(f"*   **ROI:** {roi:+.2%}\n")
        if roi > 0: f.write("\n✅ **VERDICT:** Edge Found.\n")
        else: f.write("\n❌ **VERDICT:** No Edge.\n")

if __name__ == "__main__":
    run_mountain_audit()
