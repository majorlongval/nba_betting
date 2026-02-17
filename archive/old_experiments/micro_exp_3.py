import pandas as pd
import numpy as np

def micro_exp_fatigue_unders():
    print("--- 🔬 MICRO-EXPERIMENT: B2B FATIGUE VS. TOTALS (IDEA C) ---")
    
    # 1. Load Raw Logs to accurately calculate B2B
    df_raw = pd.read_csv("projects/nba_betting/data/raw_games_2015_2024.csv")
    df_raw['GAME_DATE'] = pd.to_datetime(df_raw['GAME_DATE'])
    df_raw = df_raw.sort_values(['TEAM_ID', 'GAME_DATE'])
    
    # Calculate days since last game
    df_raw['days_rest'] = df_raw.groupby('TEAM_ID')['GAME_DATE'].diff().dt.days
    df_raw['is_b2b'] = (df_raw['days_rest'] == 1).astype(int)
    
    # 2. Re-pair into games
    df_raw['is_home'] = df_raw['MATCHUP'].str.contains('vs.')
    home = df_raw[df_raw['is_home']].copy()
    away = df_raw[~df_raw['is_home']].copy()
    merged = home.merge(away, on='GAME_ID', suffixes=('_h', '_a'))
    
    # 3. Join with Odds
    hist_odds = pd.read_csv("projects/nba_betting/data/historical_odds.csv")
    hist_odds['GAME_DATE_dt'] = pd.to_datetime(hist_odds['game_date'])
    df = merged.merge(hist_odds[['GAME_DATE_dt', 'home_team_abbrev', 'game_over_under']], 
                     left_on=['GAME_DATE_h', 'TEAM_ABBREVIATION_h'], 
                     right_on=['GAME_DATE_dt', 'home_team_abbrev'], 
                     how='inner')
    
    # 4. Define Over/Under Hit
    df['total_pts'] = df['PTS_h'] + df['PTS_a']
    df['is_over'] = (df['total_pts'] > df['game_over_under']).astype(int)
    df['is_under'] = (df['total_pts'] < df['game_over_under']).astype(int)
    
    baseline_under = df['is_under'].mean()
    print(f"Baseline Under Rate: {baseline_under:.1%}")
    
    # 5. Fatigue Scenarios
    scenarios = [
        {'name': 'Home team on B2B', 'mask': (df['is_b2b_h'] == 1)},
        {'name': 'Away team on B2B', 'mask': (df['is_b2b_a'] == 1)},
        {'name': 'Both teams on B2B', 'mask': (df['is_b2b_h'] == 1) & (df['is_b2b_a'] == 1)},
        {'name': 'Neither on B2B', 'mask': (df['is_b2b_h'] == 0) & (df['is_b2b_a'] == 0)}
    ]
    
    print(f"\n{'FATIGUE SCENARIO':<25} | {'UNDER RATE':<12} | {'VOL'}")
    print("-" * 55)
    
    for s in scenarios:
        subset = df[s['mask']]
        if len(subset) == 0: continue
        u_rate = subset['is_under'].mean()
        print(f"{s['name']:<25} | {u_rate:>11.1%} | {len(subset)}")

    # 6. Bonus: Check Efficiency drop on B2Bs
    avg_fg_rested = df_raw[df_raw['is_b2b'] == 0]['FG_PCT'].mean()
    avg_fg_b2b = df_raw[df_raw['is_b2b'] == 1]['FG_PCT'].mean()
    print(f"\nAvg FG% (Rested): {avg_fg_rested:.2%}")
    print(f"Avg FG% (B2B):    {avg_fg_b2b:.2%}")

if __name__ == "__main__":
    micro_exp_fatigue_unders()
