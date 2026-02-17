import pandas as pd
import numpy as np

def analyze_blowout_bounceback_v2():
    print("--- 🧪 EXPERIMENT #1 (Pass 2): UNDERDOG BOUNCE-BACK ---")
    
    # 1. Load data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    
    # 2. Track Previous Game Margin
    h = df[['GAME_DATE_home', 'TEAM_ID_home', 'PLUS_MINUS_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id', 'PLUS_MINUS_home': 'margin'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away', 'PLUS_MINUS_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'PLUS_MINUS_away': 'margin'})
    flat = pd.concat([h, a])
    flat['date'] = pd.to_datetime(flat['date'])
    flat = flat.sort_values(['id', 'date'])
    flat['prev_margin'] = flat.groupby('id')['margin'].shift(1)
    
    # Identify "Humiliated" teams (Lost by 25+)
    flat['humiliated'] = (flat['prev_margin'] < -25).astype(int)
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    
    df = df.merge(flat[['date_str', 'id', 'humiliated']], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'humiliated': 'h_hum'})
    df = df.merge(flat[['date_str', 'id', 'humiliated']], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'humiliated': 'a_hum'})
    
    # 3. Target: Cover when they are Home Underdogs (Proxy: Math projects a close game)
    # Since we lack spreads here, let's look at the result when they play at home.
    h_hum_df = df[df['h_hum'] == 1]
    
    # Let's compare vs. 10-game rolling average to see if they "Overperform" their norm
    flat['r_pm'] = flat.groupby('id')['margin'].transform(lambda x: x.shift(1).rolling(10).mean())
    df = df.merge(flat[['date_str', 'id', 'r_pm']], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'r_pm': 'h_r_pm'})
    
    # Filter for teams that are "Bad" (r_pm < -5) but got "Humiliated" (last loss > 25)
    trap_df = df[(df['h_hum'] == 1) & (df['h_r_pm'] < -5)]
    
    if len(trap_df) > 0:
        actual_pm = trap_df['PLUS_MINUS_home'].mean()
        overperformance = actual_pm - trap_df['h_r_pm'].mean()
        print(f"\n[Humiliated Bottom-Feeders Audit]")
        print(f"Sample Size: {len(trap_df)} games")
        print(f"Norm Margin: {trap_df['h_r_pm'].mean():.2f}")
        print(f"Actual Next Margin: {actual_pm:.2f}")
        print(f"Overperformance Score: +{overperformance:.2f} points")
        
        if overperformance > 2.0:
            print("✅ INSIGHT: Teams that get 'Humiliated' play 2+ points better than their average in the next game.")

if __name__ == "__main__":
    analyze_blowout_bounceback_v2()
