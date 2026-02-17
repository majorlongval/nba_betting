import pandas as pd
import numpy as np

def run_audit():
    df = pd.read_csv('projects/nba_betting/data/dual_sided_historical.csv')
    
    # Convert dual-sided to long format
    home = df[['GAME_DATE_home', 'TEAM_ABBREVIATION_home', 'TEAM_ABBREVIATION_away', 'WL_home', 'PLUS_MINUS_home']].copy()
    home.columns = ['DATE', 'TEAM', 'OPP', 'WL', 'MARGIN']
    
    away = df[['GAME_DATE_away', 'TEAM_ABBREVIATION_away', 'TEAM_ABBREVIATION_home', 'WL_away', 'PLUS_MINUS_away']].copy()
    away.columns = ['DATE', 'TEAM', 'OPP', 'WL', 'MARGIN']
    
    long_df = pd.concat([home, away])
    long_df['DATE'] = pd.to_datetime(long_df['DATE'])
    long_df = long_df.sort_values('DATE')

    # Filter for last 3 seasons for relevance
    long_df = long_df[long_df['DATE'] >= '2022-10-01']

    # Blowouts: Team lost by 15+
    blowouts = long_df[long_df['MARGIN'] <= -15]
    
    results = []
    for _, row in blowouts.iterrows():
        # Find next game for this team against this opponent
        next_game = long_df[
            (long_df['TEAM'] == row['TEAM']) & 
            (long_df['OPP'] == row['OPP']) & 
            (long_df['DATE'] > row['DATE'])
        ].head(1)
        
        if not next_game.empty:
            results.append({
                'team': row['TEAM'],
                'prev_margin': row['MARGIN'],
                'next_margin': next_game.iloc[0]['MARGIN'],
                'won': next_game.iloc[0]['WL'] == 'W'
            })

    rev_df = pd.DataFrame(results)
    print("--- ⚔️ REVENGE NARRATIVE AUDIT (Since 2022) ---")
    print(f"Total Blowout-Revenge Opportunities: {len(rev_df)}")
    print(f"Win Rate: {rev_df['won'].mean():.1%}")
    print(f"Average Margin in Revenge Game: {rev_df['next_margin'].mean():+.1f} pts")
    
    # Breakdown by severity of blowout
    print("\nBreakdown by Previous Loss Margin:")
    for m in [-15, -20, -25]:
        subset = rev_df[rev_df['prev_margin'] <= m]
        print(f"  Lost by {abs(m)}+: {subset['won'].mean():.1%} Win Rate ({len(subset)} samples)")

if __name__ == "__main__":
    run_audit()
