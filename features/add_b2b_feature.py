import pandas as pd
from datetime import datetime, timedelta

def add_b2b_flags(df):
    """
    Add back-to-back flags to a game dataframe.
    df must have: TEAM_ID, GAME_DATE columns
    Returns: df with 'is_b2b' column added
    """
    df = df.copy()
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values(['TEAM_ID', 'GAME_DATE'])
    
    # Calculate days since last game for each team
    df['days_since_last'] = df.groupby('TEAM_ID')['GAME_DATE'].diff().dt.days
    
    # B2B = 1 day since last game
    df['is_b2b'] = (df['days_since_last'] == 1).astype(int)
    
    return df

if __name__ == "__main__":
    # Test on historical data
    df = pd.read_csv('projects/nba_betting/data/dual_sided_historical.csv')
    
    # Convert to long format for testing
    home = df[['TEAM_ID_home', 'GAME_DATE_home']].copy()
    home.columns = ['TEAM_ID', 'GAME_DATE']
    
    with_b2b = add_b2b_flags(home)
    
    b2b_games = with_b2b[with_b2b['is_b2b'] == 1]
    print(f"--- 🏀 B2B FATIGUE AUDIT ---")
    print(f"Total B2B games found: {len(b2b_games)}")
    print(f"B2B rate: {len(b2b_games)/len(with_b2b):.1%}")
    print("\nSample B2B games:")
    print(b2b_games[['TEAM_ID', 'GAME_DATE', 'days_since_last']].head(10))
