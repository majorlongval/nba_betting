import pandas as pd
import numpy as np

def audit_rest_signals():
    print("--- 🏀 NBA SIGNAL AUDIT: THE REST FACTOR ---")
    
    # Load the 5-year dual-sided history we just built
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    
    # Flatten to calculate Rest correctly
    h = df[['GAME_DATE_home', 'TEAM_ID_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id'})
    flat = pd.concat([h, a])
    flat['date'] = pd.to_datetime(flat['date'])
    flat = flat.sort_values(['id', 'date'])
    
    flat['rest'] = flat.groupby('id')['date'].diff().dt.days
    flat['is_b2b'] = flat['rest'] == 1
    
    # Map back to game rows
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    df = df.merge(flat[['date_str', 'id', 'rest', 'is_b2b']], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'rest': 'rest_home', 'is_b2b': 'b2b_home'})
    df = df.merge(flat[['date_str', 'id', 'rest', 'is_b2b']], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'rest': 'rest_away', 'is_b2b': 'b2b_away'})
    
    # Signal 1: The 'B2B Punisher' (Home is rested, Away is B2B)
    punisher_mask = (df['b2b_away'] == True) & (df['b2b_home'] == False)
    punisher_df = df[punisher_mask]
    punisher_win_rate = (punisher_df['PLUS_MINUS_home'] > 0).mean()
    
    # Signal 2: The 'Double B2B' (Both teams on B2B)
    double_b2b_mask = (df['b2b_away'] == True) & (df['b2b_home'] == True)
    double_df = df[double_b2b_mask]
    double_win_rate = (double_df['PLUS_MINUS_home'] > 0).mean()
    
    print(f"\n[Signal: B2B Punisher]")
    print(f"Logic: Home Rested vs Away B2B")
    print(f"Historical Sample: {len(punisher_df)} games")
    print(f"Precision (Win Rate): {punisher_win_rate:.2%}")
    
    print(f"\n[Signal: Double B2B Fatigue]")
    print(f"Logic: Both teams on no rest")
    print(f"Historical Sample: {len(double_df)} games")
    print(f"Home Win Rate: {double_win_rate:.2%}")

if __name__ == "__main__":
    audit_rest_signals()
