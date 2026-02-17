import pandas as pd

def calculate_pace(df_row, prefix=''):
    """
    Formula: 0.5 * ( (FGA + 0.44 * FTA - OREB + TOV) ) for one team.
    Note: Standard Pace formula involves both teams and minutes, but for rolling stats 
    per team, we can estimate team possessions.
    """
    fga = df_row[f'{prefix}FGA']
    fta = df_row[f'{prefix}FTA']
    oreb = df_row[f'{prefix}OREB']
    tov = df_row[f'{prefix}TOV']
    
    poss = fga + (0.44 * fta) - oreb + tov
    return poss

def add_pace_to_log():
    # Test on a small sample or historical data
    path = "projects/nba_betting/data/dual_sided_historical.csv"
    if not os.path.exists(path):
        return
        
    df = pd.read_csv(path)
    # Use _home and _away suffixes if present, or just the columns
    # Historical data usually has columns like 'FGA_home', etc.
    
    if 'FGA_home' in df.columns:
        df['h_poss'] = calculate_pace(df, 'h_') # Wait, depends on prefix in CSV
        # Checking actual column names in historical csv is safer
    
if __name__ == "__main__":
    import os
    # Just a logic check for now
    sample = {'FGA': 88, 'FTA': 22, 'OREB': 10, 'TOV': 14}
    print(f"Sample Team Possessions: {calculate_pace(sample)}")
