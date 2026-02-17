import pandas as pd
import numpy as np
import os

def run_hca_audit():
    print("--- 🏠 META STUDY: ZOMBIE HOME COURT (HCA) ---")
    
    path = "projects/nba_betting/data/oddsData.csv"
    if not os.path.exists(path):
        print("❌ Error: Data not found.")
        return

    df = pd.read_csv(path)
    # Clean Data
    df = df[df['spread'] != 'NL']
    df['spread'] = pd.to_numeric(df['spread'], errors='coerce')
    df = df.dropna(subset=['spread'])
    
    # Calculate Margin relative to the ROW TEAM
    df['margin'] = df['score'] - df['opponentScore']
    df['covered'] = (df['margin'] + df['spread']) > 0
    df['push'] = (df['margin'] + df['spread']) == 0
    
    # Filter for ROAD games
    # 'home/visitor' column: 'vs' = Home, '@' = Road
    road_games = df[df['home/visitor'] == '@'].copy()
    
    print(f"Loaded {len(road_games)} Road Games.")
    
    # 1. Calculate Actual HCA Value
    # Avg Margin for Road Teams. (If HCA is +3, Road Margin should be -3)
    avg_road_margin = road_games['margin'].mean()
    implied_hca = avg_road_margin * -1
    print(f"📉 Actual HCA Value (2008-2023): {implied_hca:.2f} points")
    
    # 2. Road Underdogs
    # Spread > 0 means the Road Team is getting points (Underdog)
    road_dogs = road_games[road_games['spread'] > 0]
    
    wins = road_dogs['covered'].sum()
    pushes = road_dogs['push'].sum()
    losses = len(road_dogs) - wins - pushes
    
    win_rate = wins / (wins + losses)
    roi = (win_rate * 0.91) - (1 - win_rate)
    
    print(f"\n[Scenario: Road Underdogs]")
    print(f"Sample Size: {len(road_dogs)}")
    print(f"Win Rate: {win_rate:.2%}")
    print(f"ROI: {roi:+.2%}")
    
    # 3. Deep Road Dogs (+7 or more)
    deep_dogs = road_games[road_games['spread'] >= 7]
    wins_dd = deep_dogs['covered'].sum()
    losses_dd = len(deep_dogs) - wins_dd - deep_dogs['push'].sum()
    win_rate_dd = wins_dd / (wins_dd + losses_dd)
    roi_dd = (win_rate_dd * 0.91) - (1 - win_rate_dd)
    
    print(f"\n[Scenario: Deep Road Dogs (+7+)]")
    print(f"Sample Size: {len(deep_dogs)}")
    print(f"Win Rate: {win_rate_dd:.2%}")
    print(f"ROI: {roi_dd:+.2%}")

    # Append to Report
    with open("projects/nba_betting/experiments/zombie_home_court/REPORT.md", "a") as f:
        f.write(f"\n## 📊 Results (Executed {pd.Timestamp.now().date()})\n")
        f.write(f"*   **Actual HCA Value:** {implied_hca:.2f} points\n")
        f.write(f"*   **Road Dog Win Rate:** {win_rate:.2%} (ROI: {roi:+.2%})\n")
        f.write(f"*   **Deep Dog (+7+) Win Rate:** {win_rate_dd:.2%} (ROI: {roi_dd:+.2%})\n")
        
        if roi > 0:
            f.write("\n✅ **VERDICT:** Profitable Edge Found.\n")
        else:
            f.write("\n❌ **VERDICT:** No Edge. Market is efficient.\n")

if __name__ == "__main__":
    run_hca_audit()
