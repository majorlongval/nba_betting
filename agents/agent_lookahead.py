import pandas as pd
import numpy as np

def build_lookahead_signal():
    print("--- 🕵️ AGENT: LOOK-AHEAD DETECTOR ---")
    
    # 1. Load Schedule & Odds
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    odds = pd.read_csv("projects/nba_betting/data/merged_stats_odds.csv")
    
    # Clean Dates
    df['date'] = pd.to_datetime(df['GAME_DATE_home'])
    df = df.sort_values(['TEAM_ID_home', 'date'])
    
    # 2. Calculate Team Strength (Rolling Win %)
    # We need to know who constitutes an "Elite Opponent"
    # Simplification: Use season-to-date Win % 
    
    # Helper to get opponent strength for next game
    # This is tricky because the 'next opponent' ID is in the NEXT row
    
    # Strategy:
    # 1. Create a "Schedule" dataframe (TeamID, Date, OpponentID)
    # 2. Shift(-1) to look at next opponent.
    # 3. Join "Next Opponent's Strength" to current row.
    
    schedule = df[['date', 'TEAM_ID_home', 'TEAM_ID_away']].copy()
    schedule.columns = ['date', 'team_id', 'opp_id']
    # We need home AND away perspective schedule
    # Actually, dual_sided has home/away paired.
    # Let's flatten to Team-Date-Opponent
    
    h = df[['date', 'TEAM_ID_home', 'TEAM_ID_away', 'PLUS_MINUS_home']].rename(columns={'TEAM_ID_home':'id', 'TEAM_ID_away':'opp_id', 'PLUS_MINUS_home':'pm'})
    a = df[['date', 'TEAM_ID_away', 'TEAM_ID_home', 'PLUS_MINUS_away']].rename(columns={'TEAM_ID_away':'id', 'TEAM_ID_home':'opp_id', 'PLUS_MINUS_away':'pm'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    
    # Calculate Rolling Win % (Strength)
    flat['win'] = (flat['pm'] > 0).astype(int)
    flat['win_pct'] = flat.groupby('id')['win'].transform(lambda x: x.shift(1).rolling(30, min_periods=5).mean())
    
    # Find NEXT Opponent
    flat['next_opp_id'] = flat.groupby('id')['opp_id'].shift(-1)
    
    # Find NEXT Opponent's Strength
    # Self-join to get next opponent's win_pct at that date? 
    # No, we need next opponent's win_pct at the DATE of the next game.
    flat['next_date'] = flat.groupby('id')['date'].shift(-1)
    
    # Map strength
    # Create lookup: (id, date) -> win_pct
    strength_lookup = flat.set_index(['id', 'date'])['win_pct'].to_dict()
    
    def get_strength(row):
        try:
            return strength_lookup.get((row['next_opp_id'], row['next_date']), 0.5)
        except:
            return 0.5
            
    # Apply lookup (This might be slow, optimize with merge if needed)
    # Merging is safer
    next_opp_stats = flat[['id', 'date', 'win_pct']].rename(columns={'id':'next_opp_id', 'date':'next_date', 'win_pct':'next_opp_strength'})
    flat = flat.merge(next_opp_stats, on=['next_opp_id', 'next_date'], how='left')
    
    # SIGNAL LOGIC:
    # "Look-Ahead Spot" = Next Opponent is STRONG (>65% Win Pct)
    flat['sig_lookahead'] = (flat['next_opp_strength'] > 0.65).astype(int)
    
    print(f"Detected {sum(flat['sig_lookahead'])} Look-Ahead spots in history.")
    
    # 3. MERGE WITH ODDS TO AUDIT SPREAD PERFORMANCE
    # We need to know if they COVERED the spread in the *Current* game (the trap game)
    
    # Prepare for merge with validation script format
    # Validation script expects: [date, id, SPREAD_LINE, TARGET_COVER, sig_lookahead]
    
    odds['date_str'] = pd.to_datetime(odds['GAME_DATE']).dt.strftime('%Y-%m-%d')
    odds_subset = odds[['date_str', 'TEAM_ID', 'SPREAD_LINE', 'PLUS_MINUS']].drop_duplicates()
    
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    
    audit_df = flat.merge(odds_subset, left_on=['date_str', 'id'], right_on=['date_str', 'TEAM_ID'], how='inner')
    
    # Filter for FAVORITES only (Trap games usually imply favorites looking past weak teams)
    # Spread is negative for favorites (e.g. -7.5)
    audit_df = audit_df[audit_df['SPREAD_LINE'] < -3] # Significant favorites
    
    # Target: Did they cover?
    audit_df['cover'] = ((audit_df['pm'] + audit_df['SPREAD_LINE']) > 0).astype(int)
    
    # 4. QUICK AUDIT (Correlation)
    # Does 'sig_lookahead' correlate with NOT covering?
    
    # Look-ahead = 1
    traps = audit_df[audit_df['sig_lookahead'] == 1]
    non_traps = audit_df[audit_df['sig_lookahead'] == 0]
    
    print(f"\n[AUDIT: Favourites > -3pts]")
    print(f"Normal Games: {len(non_traps)} games | Cover Rate: {non_traps['cover'].mean():.1%}")
    print(f"Look-Ahead Spots: {len(traps)} games | Cover Rate: {traps['cover'].mean():.1%}")
    
    diff = non_traps['cover'].mean() - traps['cover'].mean()
    print(f"📉 Trap Effect: {diff:+.1%} (Positive means Look-Ahead teams cover LESS often)")
    
    if diff > 0.02:
        print("✅ VALID SIGNAL: Favorites cover less often when looking ahead.")
    else:
        print("❌ WEAK SIGNAL: No significant drop-off.")

if __name__ == "__main__":
    build_lookahead_signal()
