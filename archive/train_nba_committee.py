import pandas as pd
import numpy as np

def train_nba_specialists():
    print("--- 🏀 NBA WAR ROOM: TRAINING SPECIALIST COMMITTEE ---")
    
    # 1. Load Data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    
    # 2. Engineering Rest
    h = df[['GAME_DATE_home', 'TEAM_ID_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id'})
    flat = pd.concat([h, a])
    flat['date'] = pd.to_datetime(flat['date'])
    flat = flat.sort_values(['id', 'date'])
    
    flat['rest'] = flat.groupby('id')['date'].diff().dt.days
    flat['is_b2b'] = flat['rest'] == 1
    
    # Need to keep date as string for merging back to the CSV-loaded date strings
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    
    # Map back to dual-sided
    # Home rest
    df = df.merge(flat[['date_str', 'id', 'rest', 'is_b2b']], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'rest': 'rest_home', 'is_b2b': 'b2b_home'})
    # Away rest
    df = df.merge(flat[['date_str', 'id', 'rest', 'is_b2b']], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'rest': 'rest_away', 'is_b2b': 'b2b_away'})
    
    # SPECIALIST HUNT: B2B Punisher
    # Away team is on B2B, Home team is NOT.
    punisher_mask = (df['b2b_away'] == True) & (df['b2b_home'] == False)
    punisher_df = df[punisher_mask]
    win_rate = (punisher_df['PLUS_MINUS_home'] > 0).mean()
    
    print(f"\n[B2B Punisher Audit]")
    print(f"Sample Size: {len(punisher_df)} games")
    print(f"Home Win Rate (ML): {win_rate:.2%}")
    
    if win_rate > 0.60:
        print("✅ SUCCESS: The B2B Punisher ML logic is strong.")

if __name__ == "__main__":
    train_nba_specialists()
