import pandas as pd
import os

def build_b2b_flags():
    print("--- 🏀 TASK T46: BUILDING B2B FATIGUE FLAGS ---")
    path = "projects/nba_betting/data/dual_sided_historical.csv"
    if not os.path.exists(path):
        print("Historical data not found.")
        return
        
    df = pd.read_csv(path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE_home'])
    
    # We need to process each team's schedule
    # Combine home and away rows for each team to get their full schedule
    # Actually, the dual_sided file has one row per game with both teams.
    
    team_game_logs = []
    
    # Home perspective
    h_cols = [c for c in df.columns if c.endswith('_home')] + ['GAME_ID']
    h_df = df[h_cols].copy()
    h_df.columns = [c.replace('_home', '') for c in h_df.columns]
    h_df['GAME_DATE'] = df['GAME_DATE'] # Share the date column
    
    # Away perspective
    a_cols = [c for c in df.columns if c.endswith('_away')] + ['GAME_ID']
    a_df = df[a_cols].copy()
    a_df.columns = [c.replace('_away', '') for c in a_df.columns]
    a_df['GAME_DATE'] = df['GAME_DATE']
    
    full_logs = pd.concat([h_df, a_df]).sort_values(['TEAM_ID', 'GAME_DATE'])
    
    # Calculate B2B
    full_logs['prev_date'] = full_logs.groupby('TEAM_ID')['GAME_DATE'].shift(1)
    full_logs['is_b2b'] = (full_logs['GAME_DATE'] - full_logs['prev_date']).dt.days == 1
    full_logs['is_b2b'] = full_logs['is_b2b'].astype(float)
    
    # Map back to dual_sided
    b2b_map = full_logs.set_index(['GAME_ID', 'TEAM_ID'])['is_b2b'].to_dict()
    
    df['h_is_b2b'] = df.apply(lambda x: b2b_map.get((x['GAME_ID'], x['TEAM_ID_home']), 0.0), axis=1)
    df['a_is_b2b'] = df.apply(lambda x: b2b_map.get((x['GAME_ID'], x['TEAM_ID_away']), 0.0), axis=1)
    
    # Save
    out_path = "projects/nba_betting/data/historical_with_b2b.csv"
    df.to_csv(out_path, index=False)
    print(f"✅ Success! Saved {len(df)} games with B2B flags to {out_path}")
    
    # Summary stats
    print(f"Home B2B %: {df['h_is_b2b'].mean():.1%}")
    print(f"Away B2B %: {df['a_is_b2b'].mean():.1%}")

if __name__ == "__main__":
    build_b2b_flags()
