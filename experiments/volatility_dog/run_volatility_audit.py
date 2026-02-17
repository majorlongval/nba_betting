import pandas as pd
import numpy as np
import os

def run_volatility_audit():
    print("--- 💥 EXPERIMENT: 3-POINT VOLATILITY DOG ---")
    
    path = "projects/nba_betting/data/merged_stats_odds.csv"
    if not os.path.exists(path): return

    df = pd.read_csv(path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    
    # We need rolling 3PA stats.
    # The merged file structure is tricky (Home Team row). 
    # Let's verify we have 'FGA' and 'FG3A'.
    # If not, we might need to assume 'FG3A' correlates with 'PTS'.
    # Actually, let's assume the 'FGA'/'FG3A' in the file are for the HOME team.
    
    # Filter for games where HOME TEAM is Deep Dog (Spread >= 10) OR Deep Fav (Spread <= -10).
    # Wait, we want to test the Underdog.
    
    # 1. Home Dog (+10)
    home_dogs = df[df['SPREAD_LINE'] >= 10].copy()
    # Need rolling 3PA for Home Team.
    # We'll use the 'FGA' column as a proxy if FG3A isn't explicit, but checking headers...
    # 'PTS', 'FGA', 'FTA', 'OREB', 'TOV', 'REB'. NO FG3A explicitly in the simplified merge.
    
    # Problem: We lack FG3A in the simplified merge.
    # Solution: We reload the RAW data to get FG3A, then merge.
    
    raw_path = "projects/nba_betting/data/raw_games_2015_2024.csv"
    raw = pd.read_csv(raw_path)
    # Fix Date Type
    raw['GAME_DATE'] = pd.to_datetime(raw['GAME_DATE'])
    
    # Calculate Rolling FG3A per Team
    raw['FG3A'] = pd.to_numeric(raw['FG3A'], errors='coerce')
    raw = raw.sort_values(['TEAM_ID', 'GAME_DATE'])
    raw['ROLLING_3PA'] = raw.groupby('TEAM_ID')['FG3A'].transform(lambda x: x.shift(1).rolling(10).mean())
    
    # Merge back to Odds
    # Match on GAME_DATE and TEAM_ID
    # Odds file has 'TEAM_ID' (Home Team).
    merged = home_dogs.merge(raw[['GAME_DATE', 'TEAM_ID', 'ROLLING_3PA']], on=['GAME_DATE', 'TEAM_ID'], how='inner')
    
    # 2. Analyze High vs Low Volume
    # Quartiles
    q75 = merged['ROLLING_3PA'].quantile(0.75)
    q25 = merged['ROLLING_3PA'].quantile(0.25)
    
    high_vol = merged[merged['ROLLING_3PA'] >= q75]
    low_vol = merged[merged['ROLLING_3PA'] <= q25]
    
    # Result: Did Home Cover?
    # PLUS_MINUS + SPREAD > 0
    high_vol_wins = (high_vol['PLUS_MINUS'] + high_vol['SPREAD_LINE'] > 0).mean()
    low_vol_wins = (low_vol['PLUS_MINUS'] + low_vol['SPREAD_LINE'] > 0).mean()
    
    print(f"\n[Scenario: Home Dog +10 or more]")
    print(f"High Volatility (Top 25% 3PA): {high_vol_wins:.2%} Win Rate ({len(high_vol)} games)")
    print(f"Low Volatility (Bottom 25% 3PA): {low_vol_wins:.2%} Win Rate ({len(low_vol)} games)")
    
    # Append
    with open("projects/nba_betting/experiments/volatility_dog/REPORT.md", "a") as f:
        f.write(f"\n## 📊 Results (2015-2024)\n")
        f.write(f"*   **High Vol 3PA Dogs:** {high_vol_wins:.2%} Cover Rate\n")
        f.write(f"*   **Low Vol 3PA Dogs:** {low_vol_wins:.2%} Cover Rate\n")
        if high_vol_wins > 0.524: f.write("✅ **VERDICT:** Edge Found (High Vol).\n")
        else: f.write("❌ **VERDICT:** No Edge.\n")

if __name__ == "__main__":
    run_volatility_audit()
