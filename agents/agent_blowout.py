import pandas as pd
import numpy as np

def build_blowout_signal():
    print("--- 🤕 AGENT: BLOWOUT HANGOVER ---")
    
    # 1. Load Data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    odds = pd.read_csv("projects/nba_betting/data/merged_stats_odds.csv")
    
    # Clean & Sort
    df['date'] = pd.to_datetime(df['GAME_DATE_home'])
    df = df.sort_values(['TEAM_ID_home', 'date'])
    
    # 2. Calculate Previous Margin
    # We need a team-centric view
    h = df[['date', 'TEAM_ID_home', 'PLUS_MINUS_home']].rename(columns={'TEAM_ID_home':'id', 'PLUS_MINUS_home':'pm'})
    a = df[['date', 'TEAM_ID_away', 'PLUS_MINUS_away']].rename(columns={'TEAM_ID_away':'id', 'PLUS_MINUS_away':'pm'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    
    flat['prev_pm'] = flat.groupby('id')['pm'].shift(1)
    
    # SIGNAL: Did they WIN big last game?
    # Thresholds to test: +15, +20, +25
    flat['sig_blowout_15'] = (flat['prev_pm'] >= 15).astype(int)
    flat['sig_blowout_20'] = (flat['prev_pm'] >= 20).astype(int)
    flat['sig_blowout_25'] = (flat['prev_pm'] >= 25).astype(int)
    
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    
    # Merge back to Home/Away dataframe
    # We want to know if HOME team has a hangover OR if AWAY team has a hangover
    
    df['date_str'] = df['date'].dt.strftime('%Y-%m-%d')
    
    # Join Home Signals
    df = df.merge(flat[['date_str', 'id', 'sig_blowout_15', 'sig_blowout_20', 'sig_blowout_25']], 
                  left_on=['date_str', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='inner') \
           .rename(columns={'sig_blowout_15':'h_blowout_15', 'sig_blowout_20':'h_blowout_20', 'sig_blowout_25':'h_blowout_25'}) \
           .drop(columns=['id'])
           
    # Join Away Signals
    df = df.merge(flat[['date_str', 'id', 'sig_blowout_15', 'sig_blowout_20', 'sig_blowout_25']], 
                  left_on=['date_str', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='inner') \
           .rename(columns={'sig_blowout_15':'a_blowout_15', 'sig_blowout_20':'a_blowout_20', 'sig_blowout_25':'a_blowout_25'}) \
           .drop(columns=['id'])

    # 3. Merge Odds for Audit
    odds['date_str'] = pd.to_datetime(odds['GAME_DATE']).dt.strftime('%Y-%m-%d')
    odds_subset = odds[['date_str', 'TEAM_ID', 'SPREAD_LINE']].drop_duplicates()
    
    audit_df = df.merge(odds_subset, left_on=['date_str', 'TEAM_ID_home'], right_on=['date_str', 'TEAM_ID'], how='inner')
    
    # Target: Did Home Cover?
    audit_df['home_cover'] = ((audit_df['PLUS_MINUS_home'] + audit_df['SPREAD_LINE']) > 0).astype(int)
    
    # 4. AUDIT
    # Hypothesis: Teams with Hangover FAIL to cover.
    # So if h_blowout_20 == 1, we expect home_cover to be LOW (< 50%).
    # If a_blowout_20 == 1, we expect home_cover to be HIGH (> 50%) because Away fails.
    
    print("\n[AUDIT: BLOWOUT HANGOVER]")
    
    # Test Home Hangover
    for threshold in ['15', '20', '25']:
        col = f'h_blowout_{threshold}'
        
        hangover_games = audit_df[audit_df[col] == 1]
        normal_games = audit_df[audit_df[col] == 0]
        
        cover_rate = hangover_games['home_cover'].mean()
        print(f"Home Won by {threshold}+: {len(hangover_games)} games | Next Game Cover Rate: {cover_rate:.1%}")
        
        if cover_rate < 0.48:
            print(f"✅ VALID FADE: Betting AGAINST Home team yields {1-cover_rate:.1%} Win Rate")
        else:
            print(f"❌ No Edge (Market adjusts)")

    # Test Away Hangover
    print("\n[Away Team Hangover]")
    for threshold in ['15', '20', '25']:
        col = f'a_blowout_{threshold}'
        
        hangover_games = audit_df[audit_df[col] == 1]
        # If Away has hangover, they should FAIL to cover.
        # This means HOME should COVER more often.
        
        home_cover_rate = hangover_games['home_cover'].mean()
        print(f"Away Won by {threshold}+: {len(hangover_games)} games | Home Cover Rate: {home_cover_rate:.1%}")
        
        if home_cover_rate > 0.52:
            print(f"✅ VALID FADE: Betting ON Home team (Fading Away) yields {home_cover_rate:.1%} Win Rate")

if __name__ == "__main__":
    build_blowout_signal()
