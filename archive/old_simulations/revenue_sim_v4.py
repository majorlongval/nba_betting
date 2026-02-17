
import pandas as pd
import numpy as np

# Load data
df = pd.read_csv('projects/nba_betting/data/merged_stats_odds.csv')
df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
# Use 2024-25 Season
audit = df[df['GAME_DATE'] >= '2024-10-22'].sort_values('GAME_DATE').copy()

bankroll = 100.0
history = [100.0]

def spread_to_prob(spread):
    return 1 / (1 + 10**(spread / 15))

# Simulation using AUDITED win rate (73.2%) 
# Strategy: Only bet when edge > 5% (Safety Margin)
for date, day_games in audit.groupby('GAME_DATE'):
    daily_bets = []
    for _, game in day_games.iterrows():
        p_market = spread_to_prob(game['SPREAD_LINE'])
        p_audited = 0.732 
        odds = 1 / (p_market * 1.05) 
        
        b = odds - 1
        if b <= 0: continue
        q = 1 - p_audited
        edge = (b * p_audited - q) / b
        
        # ADD SAFETY MARGIN: Only bet if Edge > 5%
        if edge > 0.05:
            # Use Eighth-Kelly (0.125x) for prudence
            f_star = edge * 0.125
            won = 1 if game['PLUS_MINUS'] > 0 else 0
            daily_bets.append({'stake_pct': f_star, 'odds': odds, 'won': won})
    
    total_stake_pct = sum(b['stake_pct'] for b in daily_bets)
    if total_stake_pct > 0:
        # Cap daily exposure to 20% max total
        daily_cap = 0.20
        scale = daily_cap / total_stake_pct if total_stake_pct > daily_cap else 1.0
        for b in daily_bets:
            stake = bankroll * b['stake_pct'] * scale
            if b['won']:
                bankroll += stake * (b['odds'] - 1)
            else:
                bankroll -= stake
    history.append(bankroll)

print(f'--- PRUDENT AUDIT: 5% Edge Filter + 20% Daily Cap ---')
print(f'Starting Bankroll: $100.00')
print(f'Final Bankroll:    ${bankroll:.2f}')
print(f'Total Return:      {((bankroll-100)/100):.1%}')
print(f'Peak Balance:      ${max(history):.2f}')
print(f'Deepest Drawdown:  ${min(history):.2f}')
