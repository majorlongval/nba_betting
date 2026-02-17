import pandas as pd
import numpy as np

def create_professional_dataset():
    print("Building clean slate: Dual-team dataset...")
    df = pd.read_csv("projects/nba_betting/data/raw_games_2015_2024.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE')
    
    # We need to split into Home and Away dataframes and then merge them on GAME_ID
    # In nba_api, 'MATCHUP' contains 'vs.' for Home and '@' for Away
    home_df = df[df['MATCHUP'].str.contains('vs.')].copy()
    away_df = df[df['MATCHUP'].str.contains('@')].copy()
    
    # Merge on GAME_ID
    merged = home_df.merge(
        away_df, 
        on=['GAME_ID', 'GAME_DATE'], 
        suffixes=('_HOME', '_AWAY')
    )
    
    # Now we have a row with stats for BOTH teams. 
    # Let's calculate Rolling Stats for both sides before the game.
    # We'll use the original 'df' to calculate rolling stats to ensure chronological order.
    
    stat_cols = ['PTS', 'FG_PCT', 'FG3_PCT', 'FT_PCT', 'OREB', 'DREB', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'PLUS_MINUS']
    
    for col in stat_cols:
        # 5-game rolling
        df[f'{col}_ROLL5'] = df.groupby('TEAM_ID')[col].transform(lambda x: x.shift(1).rolling(5).mean())
        # 10-game rolling
        df[f'{col}_ROLL10'] = df.groupby('TEAM_ID')[col].transform(lambda x: x.shift(1).rolling(10).mean())

    # Re-split and merge with rolling stats
    home_rolling = df[df['MATCHUP'].str.contains('vs.')].copy()
    away_rolling = df[df['MATCHUP'].str.contains('@')].copy()
    
    final_merged = home_rolling.merge(
        away_rolling, 
        on=['GAME_ID', 'GAME_DATE'], 
        suffixes=('_HOME', '_AWAY')
    )
    
    # Bring in the Actual Market Spreads from the CSV Jord sent
    odds_df = pd.read_csv("projects/nba_betting/data/historical_odds.csv")
    odds_df['GAME_DATE'] = pd.to_datetime(odds_df['game_date'])
    
    # Merge odds (Match on Date and Home Team Abbreviation)
    final_with_odds = final_merged.merge(
        odds_df[['GAME_DATE', 'home_team_abbrev', 'line', 'game_over_under']], 
        left_on=['GAME_DATE', 'TEAM_ABBREVIATION_HOME'], 
        right_on=['GAME_DATE', 'home_team_abbrev'],
        how='inner'
    )
    
    # Target 1: Did Home Team cover spread?
    final_with_odds['TARGET_SPREAD'] = (final_with_odds['PLUS_MINUS_HOME'] + final_with_odds['line'] > 0).astype(int)
    # Target 2: Actual Total Points
    final_with_odds['ACTUAL_TOTAL'] = final_with_odds['PTS_HOME'] + final_with_odds['PTS_AWAY']
    # Target 3: Did it go OVER?
    final_with_odds['TARGET_OVER'] = (final_with_odds['ACTUAL_TOTAL'] > final_with_odds['game_over_under']).astype(int)
    
    # NEW: Store Star Power Cache for today
    # (Simulated for Feb 1st Beta)
    fatigue_data = {
        'Celtics': 0.98, 'Bucks': 1.02, 'Pistons': 1.14, 'Nets': 1.05,
        'Thunder': 0.89, 'Nuggets': 1.08, 'Knicks': 1.12, 'Lakers': 1.15,
        'Spurs': 0.94, 'Magic': 1.01
    }
    import json
    with open('projects/nba_betting/data/star_fatigue_cache.json', 'w') as f:
        json.dump(fatigue_data, f)
    
    output_path = "projects/nba_betting/data/pro_dataset_v1.csv"
    final_with_odds.to_csv(output_path, index=False)
    print(f"Professional Dataset ready: {len(final_with_odds)} games. Saved to {output_path}")

if __name__ == "__main__":
    create_professional_dataset()
