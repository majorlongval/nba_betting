
import pandas as pd
import numpy as np

df = pd.read_csv('projects/nba_betting/data/merged_stats_odds.csv')
df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
audit = df[df['GAME_DATE'] >= '2024-10-22'].sort_values('GAME_DATE').copy()

def spread_to_prob(spread):
    return 1 / (1 + 10**(spread / 15))

def run_sim(label, fraction, edge_filter, daily_cap):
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
            
            if edge > edge_filter:
                f_star = edge * fraction
                won = 1 if game['PLUS_MINUS'] > 0 else 0
                daily_bets.append({'stake_pct': f_star, 'odds': odds, 'won': won})
        
        total_stake_pct = sum(b['stake_pct'] for b in daily_bets)
        if total_stake_pct > 0:
            scale = daily_cap / total_stake_pct if total_stake_pct > daily_cap else 1.0
            for b in daily_bets:
                # FIXED UNIT CASE
                actual_stake_pct = 0.02 if fraction == 0 else b['stake_pct'] * scale
                stake = bankroll * actual_stake_pct
                if b['won']: bankroll += stake * (b['odds'] - 1)
                else: bankroll -= stake
        history.append(bankroll)
    
    print(f'\n--- {label} ---')
    print(f'Final Bankroll: ${bankroll:.2f} | Peak: ${max(history):.2f} | Drawdown: ${min(history):.2f}')

run_sim("QUARTER-KELLY (0.25x) - HIGH RISK", 0.25, 0.05, 1.0)
run_sim("QUARTER-KELLY (0.25x) - PRUDENT (25% CAP)", 0.25, 0.05, 0.25)
run_sim("EIGHTH-KELLY (0.125x) - ULTRA PRUDENT (20% CAP)", 0.125, 0.05, 0.20)
run_sim("FIXED 2% UNIT - CONTROL", 0.0, 0.05, 1.0)
