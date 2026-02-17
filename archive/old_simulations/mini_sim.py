
import pandas as pd
import numpy as np

df = pd.read_csv('projects/nba_betting/data/merged_stats_odds.csv')
df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
audit = df[df['GAME_DATE'] >= '2024-10-22'].sort_values('GAME_DATE').copy()

def spread_to_prob(spread):
    return 1 / (1 + 10**(spread / 15))

# RAW QUARTER KELLY SIM (No Caps, No Filters)
bankroll = 100.0
history = [100.0]
for date, day_games in audit.groupby('GAME_DATE'):
    daily_bets = []
    for _, game in day_games.iterrows():
        p_market = spread_to_prob(game['SPREAD_LINE'])
        p_jarvis = 0.732 
        odds = 1 / (p_market * 1.05) 
        b = odds - 1
        if b <= 0: continue
        q = 1 - p_jarvis
        edge = (b * p_jarvis - q) / b
        if edge > 0:
            daily_bets.append({'stake_pct': edge * 0.25, 'odds': odds, 'won': (1 if game['PLUS_MINUS'] > 0 else 0)})
    
    total_pct = sum(b['stake_pct'] for b in daily_bets)
    if total_pct > 0:
        scale = 1.0 if total_pct <= 1.0 else 1.0 / total_pct
        for b in daily_bets:
            stake = bankroll * b['stake_pct'] * scale
            if b['won']: bankroll += stake * (b['odds'] - 1)
            else: bankroll -= stake
    history.append(bankroll)

print(f'Final: ${bankroll:.2f} | Peak: ${max(history):.2f}')
