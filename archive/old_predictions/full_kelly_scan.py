import pandas as pd
import numpy as np
import pickle
import time
from nba_api.stats.endpoints import leaguegamefinder
import datetime

def unified_kelly_scan_v2(bankroll=105.50):
    print("--- 🧮 UNIFIED KELLY CRITERION SCAN: FULL ML SLATE ---")
    
    with open('projects/nba_betting/models/moneyline_win_prob_v1.pkl', 'rb') as f:
        ml_model = pickle.load(f)
    
    matchups = [
        {'h': 'NYK', 'h_id': 1610612752, 'a': 'DEN', 'a_id': 1610612743, 'bet_on': 'h', 'odds': 1.40},
        {'h': 'TOR', 'h_id': 1610612761, 'a': 'MIN', 'a_id': 1610612750, 'bet_on': 'h', 'odds': 2.30},
        {'h': 'HOU', 'h_id': 1610612745, 'a': 'BOS', 'a_id': 1610612738, 'bet_on': 'h', 'odds': 1.53},
        {'h': 'MIL', 'h_id': 1610612749, 'a': 'NOP', 'a_id': 1610612740, 'bet_on': 'h', 'odds': 2.50},
        {'h': 'SAS', 'h_id': 1610612759, 'a': 'OKC', 'a_id': 1610612760, 'bet_on': 'h', 'odds': 2.00},
        {'h': 'SAC', 'h_id': 1610612758, 'a': 'MEM', 'a_id': 1610612763, 'bet_on': 'h', 'odds': 1.91},
        {'h': 'LAC', 'h_id': 1610612746, 'a': 'CLE', 'a_id': 1610612739, 'bet_on': 'h', 'odds': 2.10},
    ]

    finder = leaguegamefinder.LeagueGameFinder(season_type_nullable='Regular Season', league_id_nullable='00')
    all_games = finder.get_data_frames()[0]
    ml_feats = ['PTS', 'FG_PCT', 'FG3_PCT', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'PLUS_MINUS']
    
    print(f"\n{'MATCHUP':<15} | {'WIN %':<8} | {'ODDS':<6} | {'KELLY %':<10} | {'STAKE ($)'}")
    print("-" * 65)
    
    fractional_kelly = 0.25
    results = []
    
    for m in matchups:
        h_l10 = all_games[all_games['TEAM_ID'] == m['h_id']].sort_values('GAME_DATE', ascending=False).head(10)
        a_l10 = all_games[all_games['TEAM_ID'] == m['a_id']].sort_values('GAME_DATE', ascending=False).head(10)
        
        ml_input = {f'{f}_DIFF_ROLL10': h_l10[f].mean() - a_l10[f].mean() for f in ml_feats}
        p = ml_model.predict_proba(pd.DataFrame([ml_input]))[0][1]
        
        # Kelly Logic
        b = m['odds'] - 1
        q = 1 - p
        f_star = (b * p - q) / b
        
        if f_star > 0:
            applied = f_star * fractional_kelly
            stake = bankroll * applied
            verdict = f"{applied:>9.1%} | ${stake:>8.2f}"
        else:
            applied = 0
            stake = 0
            verdict = f"{'PASS':>9} | $    0.00"
            
        print(f"{m['h']+' vs '+m['a']:<15} | {p:>7.1%} | {m['odds']:>6.2f} | {verdict}")
        results.append({'name': m['h'], 'stake': stake})

    total_stake = sum(r['stake'] for r in results)
    print("-" * 65)
    print(f"TOTAL CAPITAL ALLOCATED: ${total_stake:.2f} ({(total_stake/bankroll)*100:.1f}% of bankroll)")

if __name__ == "__main__":
    unified_kelly_scan_v2()
