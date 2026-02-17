import pandas as pd
import numpy as np

def merge_data():
    print("Loading datasets...")
    stats_df = pd.read_csv("projects/nba_betting/data/raw_games_2015_2024.csv")
    odds_df = pd.read_csv("projects/nba_betting/data/historical_odds.csv")
    
    # Normalize Dates
    stats_df['GAME_DATE'] = pd.to_datetime(stats_df['GAME_DATE'])
    odds_df['GAME_DATE'] = pd.to_datetime(odds_df['game_date'])
    
    # We need to map stats to the odds. 
    # odds_df has one row per game. stats_df has two.
    # Let's create a 'home' and 'away' version of stats_df to merge properly.
    
    # Merge Home Stats
    merged = odds_df.merge(
        stats_df, 
        left_on=['GAME_DATE', 'home_team_abbrev'], 
        right_on=['GAME_DATE', 'TEAM_ABBREVIATION'],
        how='inner'
    )
    
    # Filter for relevant columns and rename to indicate 'Home'
    # Actually, let's keep it simple: we want to predict if the HOME team covers the line.
    # The 'line' in your CSV seems to be the Home team's spread (negative if favorite).
    
    # Clean up
    final_df = merged[['GAME_DATE', 'TEAM_ID', 'TEAM_ABBREVIATION', 'PLUS_MINUS', 'line', 'PTS', 'FGA', 'FTA', 'OREB', 'TOV', 'REB', 'MATCHUP']].copy()
    final_df.rename(columns={'line': 'SPREAD_LINE'}, inplace=True)
    
    # Drop duplicates if any
    final_df = final_df.drop_duplicates()
    
    output_path = "projects/nba_betting/data/merged_stats_odds.csv"
    final_df.to_csv(output_path, index=False)
    print(f"Merged {len(final_df)} games with odds. Saved to {output_path}")

if __name__ == "__main__":
    merge_data()
