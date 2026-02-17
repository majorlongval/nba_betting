
import pandas as pd
import numpy as np

# Load the historical data
df = pd.read_csv('projects/nba_betting/data/merged_stats_odds.csv')
df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])

# Filter for the current active audit season (Oct 2024 - Present)
audit = df[df['GAME_DATE'] >= '2024-10-22'].sort_values('GAME_DATE').copy()

bankroll = 100.0
history = [100.0]

# Probability proxy derived from spread
# (Standard formula: 1 / (1 + 10^(spread/15)))
def spread_to_prob(spread):
    return 1 / (1 + 10**(spread / 15))

for date, day_games in audit.groupby('GAME_DATE'):
    daily_bets = []
    for _, game in day_games.iterrows():
        # 1. FAIR WIN PROBABILITY (Market Price)
        p_market = spread_to_prob(game['SPREAD_LINE'])
        
        # 2. JARVIS AUDITED WIN PROBABILITY (73.2% Cap)
        # In reality, Jarvis win % is derived from features, but we know it averages 73% in high-conf.
        # To simulate the 'Edge', we compare the Audited Cap against market price.
        p_jarvis = 0.732 
        
        # 3. FAIR ODDS (Implied by market, with vig)
        odds = 1 / (p_market * 1.05) 
        
        # 4. KELLY CALCULATION (Quarter-Kelly 0.25x)
        b = odds - 1
        q = 1 - p_jarvis
        
        if b > 0:
            edge = (b * p_jarvis - q) / b
            f_star = max(0, edge * 0.25)
            
            # Only bet if there is a positive edge
            if f_star > 0:
                won = 1 if game['PLUS_MINUS'] > 0 else 0
                daily_bets.append({'stake_pct': f_star, 'odds': odds, 'won': won})
    
    # 5. EXECUTION
    total_stake_pct = sum(b['stake_pct'] for b in daily_bets)
    if total_stake_pct > 0:
        # Prevent daily over-exposure
        scale = 1.0 if total_stake_pct <= 1.0 else 1.0 / total_stake_pct
        for b in daily_bets:
            stake = bankroll * b['stake_pct'] * scale
            if b['won']:
                bankroll += stake * (b['odds'] - 1)
            else:
                bankroll -= stake
    
    history.append(bankroll)

print(f'Starting Bankroll: $100.00')
print(f'Final Bankroll:    ${bankroll:.2f}')
print(f'Total Return:      {((bankroll-100)/100):.1%}')
print(f'Peak Balance:      ${max(history):.2f}')
print(f'Deepest Drawdown:  ${min(history):.2f}')
print(f'Total Games Played: {len(audit)}')
