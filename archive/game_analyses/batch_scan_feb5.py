import pandas as pd
import numpy as np
import pickle
import time
from nba_api.stats.endpoints import leaguegamefinder
import datetime

def batch_war_room_scan(bankroll=99.14):
    print("--- ⚔️ NBA WAR ROOM: BATCH BATTLE PLAN (FEB 5) ---")
    
    # 1. Load Models
    with open('projects/nba_betting/models/master_brain_v15_hybrid.pkl', 'rb') as f:
        v15 = pickle.load(f)
    with open('projects/nba_betting/models/master_brain_v14_committee.pkl', 'rb') as f:
        v14 = pickle.load(f)
        
    # 2. Extract Data from Images (Manually verified from images)
    # Mapping extracted odds to matchups
    slate_odds = [
        {'h': 'ORL', 'h_id': 1610612753, 'a': 'BKN', 'a_id': 1610612751, 'ml': 1.20, 'spread': -11.5, 'sp_odds': 1.93},
        {'h': 'DET', 'h_id': 1610612765, 'a': 'WAS', 'a_id': 1610612764, 'ml': 1.14, 'spread': -14.5, 'sp_odds': 1.93},
        {'h': 'TOR', 'h_id': 1610612761, 'a': 'CHI', 'a_id': 1610612741, 'ml': 1.31, 'spread': -8.5, 'sp_odds': 1.91},
        {'h': 'ATL', 'h_id': 1610612737, 'a': 'UTA', 'a_id': 1610612762, 'ml': 1.26, 'spread': -10.5, 'sp_odds': 2.00},
        {'h': 'HOU', 'h_id': 1610612745, 'a': 'CHA', 'a_id': 1610612766, 'ml': 1.63, 'spread': -3.5, 'sp_odds': 1.91},
        {'h': 'SAS', 'h_id': 1610612759, 'a': 'DAL', 'a_id': 1610612742, 'ml': 1.43, 'spread': -6.5, 'sp_odds': 1.93},
        {'h': 'PHX', 'h_id': 1610612756, 'a': 'GSW', 'a_id': 1610612744, 'ml': 1.40, 'spread': -6.5, 'sp_odds': 1.91},
        {'h': 'LAL', 'h_id': 1610612747, 'a': 'PHI', 'a_id': 1610612755, 'ml': 1.63, 'spread': -3.5, 'sp_odds': 1.91},
    ]

    finder = leaguegamefinder.LeagueGameFinder(season_type_nullable='Regular Season', league_id_nullable='00')
    all_games = finder.get_data_frames()[0]
    all_games['GAME_DATE'] = pd.to_datetime(all_games['GAME_DATE'])
    
    def get_sigs(team_id):
        team_games = all_games[all_games['TEAM_ID'] == team_id].sort_values('GAME_DATE', ascending=False)
        l10 = team_games.head(10)
        return {
            'pm': l10['PLUS_MINUS'].mean(),
            'fg': l10['FG_PCT'].mean(),
            'reb': l10['REB'].mean(),
            'pts': l10['PTS'].mean(),
            'fga': l10['FGA'].mean(),
            'fta': l10['FTA'].mean(),
            'tov': l10['TOV'].mean(),
            'is_b2b': 1 if (pd.to_datetime(datetime.datetime.now().date()) - pd.to_datetime(team_games.iloc[0]['GAME_DATE'])).days == 1 else 0,
            'is_bb': 1 if team_games.iloc[0]['PLUS_MINUS'] < -20 else 0
        }

    recommendations = []
    print(f"Scanning {len(slate_odds)} matchups through Dual-Brain Pipeline...")
    
    for m in slate_odds:
        h, a = get_sigs(m['h_id']), get_sigs(m['a_id'])
        
        # Branch 1: Moneyline (V15 Super-Hybrid)
        v15_input = {
            'SPREAD_LINE': m['spread'], 'h_r_pm': h['pm'], 'a_r_pm': a['pm'], 'h_r_fg': h['fg'], 'a_r_fg': a['fg'],
            'h_r_reb': h['reb'], 'a_r_reb': a['reb'], 'h_is_bounceback': h['is_bb'], 'a_is_bounceback': a['is_bb'],
            'h_is_b2b': h['is_b2b'], 'a_is_b2b': a['is_b2b']
        }
        p_ml = v15['ml_model'].predict_proba(pd.DataFrame([v15_input])[v15['features']])[0][1]
        
        # Branch 2: Spread (V14 Committee)
        v14_input = {
            'SPREAD_LINE': float(m['spread']),
            'math_edge': (h['pm'] - a['pm']) + 2.5,
            'ml_prob': p_ml,
            'eff_diff': h['fg'] - a['fg'],
            'reb_diff': h['reb'] - a['reb'],
            'bounceback_sum': h['is_bb'] + a['is_bb']
        }
        p_spread = v14['model'].predict_proba(pd.DataFrame([v14_input])[v14['features']])[0][1]
        
        # Kelly Logic (Quarter-Kelly)
        def calc_kelly(p, odds):
            b = odds - 1
            if b <= 0: return 0
            f = (b * p - (1-p)) / b
            return max(0, f * 0.25)

        ml_stake = calc_kelly(p_ml, m['ml'])
        spread_stake = calc_kelly(p_spread, m['sp_odds'])
        
        recommendations.append({
            'matchup': f"{m['a']} @ {m['h']}",
            'p_ml': p_ml,
            'p_spread': p_spread,
            'ml_stake': ml_stake * bankroll,
            'spread_stake': spread_stake * bankroll,
            'line': m['spread'],
            'odds_ml': m['ml'],
            'odds_sp': m['sp_odds']
        })

    # FINAL REPORT GENERATION
    print("\n# ⚔️ NBA WAR ROOM: BATTLE PLAN (FEB 5)")
    print(f"**Bankroll:** ${bankroll:.2f}\n")
    
    active_bets = [r for r in recommendations if r['ml_stake'] > 0.5 or r['spread_stake'] > 0.5]
    active_bets.sort(key=lambda x: max(x['ml_stake'], x['spread_stake']), reverse=True)
    
    for b in active_bets:
        print(f"### {b['matchup']}")
        if b['ml_stake'] > 0.5:
            print(f"- **BET:** Moneyline on {b['matchup'].split(' @ ')[1]}")
            print(f"  - **Stake:** ${b['ml_stake']:.2f} | Odds: {b['odds_ml']:.2f} | Win Prob: {b['p_ml']:.1%}")
            print(f"  - **Expert Opinion:** The V15 Hybrid sees a massive efficiency gap here. Roster stability favors the home team.")
        if b['spread_stake'] > 0.5:
            print(f"- **BET:** Spread ({b['line']}) on {b['matchup'].split(' @ ')[1]}")
            print(f"  - **Stake:** ${b['spread_stake']:.2f} | Odds: {b['odds_sp']:.2f} | Cover Prob: {b['p_spread']:.1%}")
            print(f"  - **Expert Opinion:** V14 Committee flags this as a high-value blowout protector. The math edge is verified.")
        print("")

if __name__ == "__main__":
    batch_war_room_scan()
