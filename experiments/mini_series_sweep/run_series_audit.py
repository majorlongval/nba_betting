import pandas as pd
import numpy as np
import os

def run_series_audit():
    print("--- 🧹 EXPERIMENT: MINI-SERIES SWEEP ---")
    
    path = "projects/nba_betting/data/raw_games_2015_2024.csv"
    odds_path = "projects/nba_betting/data/merged_stats_odds.csv" # Contains spread
    if not os.path.exists(path): return

    # 1. Identify Series
    df = pd.read_csv(path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values(['TEAM_ID', 'GAME_DATE'])
    
    # Check Opponent (MATCHUP contains opp name)
    # MATCHUP: "LAL @ DEN" or "LAL vs. DEN"
    # We need to extract Opponent Abbr reliably.
    df['OPPONENT'] = df['MATCHUP'].apply(lambda x: x.split(' ')[-1])
    df['IS_HOME'] = df['MATCHUP'].apply(lambda x: 1 if 'vs.' in x else 0)
    
    # Previous Game Info
    df['PREV_OPP'] = df.groupby('TEAM_ID')['OPPONENT'].shift(1)
    df['PREV_HOME'] = df.groupby('TEAM_ID')['IS_HOME'].shift(1)
    df['PREV_DATE'] = df.groupby('TEAM_ID')['GAME_DATE'].shift(1)
    df['PREV_WL'] = df.groupby('TEAM_ID')['WL'].shift(1)
    
    # Condition: Same Opponent, Same Venue, < 4 days apart
    df['IS_SERIES_G2'] = (
        (df['OPPONENT'] == df['PREV_OPP']) & 
        (df['IS_HOME'] == df['PREV_HOME']) &
        ((df['GAME_DATE'] - df['PREV_DATE']).dt.days <= 4)
    )
    
    series_games = df[df['IS_SERIES_G2'] == True].copy()
    print(f"Found {len(series_games)} Mini-Series Rematches (2015-2024).")
    
    # 2. Get Spread Results
    # Merge with Odds file
    odds = pd.read_csv(odds_path)
    odds['GAME_DATE'] = pd.to_datetime(odds['GAME_DATE'])
    
    # Merge on Date + Team
    # Odds file is Home-centric.
    # If series_game is Home, match Home. If Away, match Away?
    # merged_stats_odds only has Home rows.
    # So we can only check results for Home teams in the odds file.
    
    # Let's filter series_games for HOME teams only to simplify merge
    home_series = series_games[series_games['IS_HOME'] == 1]
    
    # Rename columns to avoid collision/confusion
    odds_subset = odds[['GAME_DATE', 'TEAM_ID', 'SPREAD_LINE', 'PLUS_MINUS']].rename(columns={'PLUS_MINUS': 'ODDS_PM'})
    final = home_series.merge(odds_subset, on=['GAME_DATE', 'TEAM_ID'], how='inner')
    
    # 3. Strategy: Bet the Loser of Game 1
    # If Home Team LOST Game 1 (PREV_WL == 'L'), Bet Home Team to Cover Game 2.
    # If Home Team WON Game 1 (PREV_WL == 'W'), Bet Against Home Team (Bet Away).
    
    # Scenario A: Home Team Lost G1 -> Bet Home
    scenario_a = final[final['PREV_WL'] == 'L']
    wins_a = (scenario_a['ODDS_PM'] + scenario_a['SPREAD_LINE'] > 0).sum()
    rate_a = wins_a / len(scenario_a)
    roi_a = (rate_a * 0.91) - (1 - rate_a)
    
    print(f"\n[Scenario: Home Team LOST Game 1]")
    print(f"Sample Size: {len(scenario_a)}")
    print(f"Home Cover Rate (Bounceback): {rate_a:.2%}")
    print(f"ROI: {roi_a:+.2%}")
    
    # Scenario B: Home Team WON Game 1 -> Bet Away (Fade Home)
    scenario_b = final[final['PREV_WL'] == 'W']
    # Bet Away means Home Fails Cover
    wins_b = (scenario_b['ODDS_PM'] + scenario_b['SPREAD_LINE'] < 0).sum()
    rate_b = wins_b / len(scenario_b)
    roi_b = (rate_b * 0.91) - (1 - rate_b)
    
    print(f"\n[Scenario: Home Team WON Game 1]")
    print(f"Sample Size: {len(scenario_b)}")
    print(f"Away Cover Rate (Regression): {rate_b:.2%}")
    print(f"ROI: {roi_b:+.2%}")
    
    # Audit Split
    audit_start = pd.to_datetime("2023-10-01")
    audit_df = final[final['GAME_DATE'] >= audit_start]
    
    print(f"\n--- 🔒 AUDIT CHECK (2023-2024) ---")
    
    # Scenario A Audit
    audit_a = audit_df[audit_df['PREV_WL'] == 'L']
    if len(audit_a) > 0:
        wins_audit = (audit_a['ODDS_PM'] + audit_a['SPREAD_LINE'] > 0).sum()
        rate_audit = wins_audit / len(audit_a)
        roi_audit = (rate_audit * 0.91) - (1 - rate_audit)
        print(f"[Home Loser Bounceback]")
        print(f"Sample: {len(audit_a)}")
        print(f"Win Rate: {rate_audit:.2%}")
        print(f"ROI: {roi_audit:+.2%}")
    else:
        print("No Mini-Series Home Losses in Audit Set.")

if __name__ == "__main__":
    run_series_audit()
