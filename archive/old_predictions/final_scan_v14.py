import pandas as pd
import numpy as np
import pickle
import time
from nba_api.stats.endpoints import leaguegamefinder, scoreboardv2
import datetime

def final_v14_committee_scan():
    print("--- 🏛️ NBA WAR ROOM: FINAL V14 COMMITTEE SCAN (FEB 4) ---")
    
    # 1. Load Champion models
    with open('projects/nba_betting/models/moneyline_win_prob_v1.pkl', 'rb') as f:
        v1_ml = pickle.load(f)
    with open('projects/nba_betting/models/master_brain_v14_committee.pkl', 'rb') as f:
        v14_spread = pickle.load(f)
        
    # 2. Get Slate
    today = datetime.datetime.now().strftime('%Y-%m-%d')
    sb = scoreboardv2.ScoreboardV2(game_date=today)
    slate = sb.get_data_frames()[0]
    
    finder = leaguegamefinder.LeagueGameFinder(season_type_nullable='Regular Season', league_id_nullable='00')
    all_games = finder.get_data_frames()[0]
    
    def get_sigs(team_id):
        team_games = all_games[all_games['TEAM_ID'] == team_id].sort_values('GAME_DATE', ascending=False)
        l10 = team_games.head(10)
        return {
            'pm': l10['PLUS_MINUS'].mean(),
            'fg': l10['FG_PCT'].mean(),
            'reb': l10['REB'].mean(),
            'pts': l10['PTS'].mean(),
            'fga': l10['FGA'].mean(),
            'ft': l10['FT_PCT'].mean(),
            'fg3': l10['FG3_PCT'].mean(),
            'tov': l10['TOV'].mean(),
            'ast': l10['AST'].mean(),
            'stl': l10['STL'].mean(),
            'blk': l10['BLK'].mean(),
            'bb': 1 if team_games.iloc[0]['PLUS_MINUS'] < -20 else 0
        }

    recommendations = []
    for _, game in slate.iterrows():
        h_id, a_id = game['HOME_TEAM_ID'], game['VISITOR_TEAM_ID']
        try:
            h_name = all_games[all_games['TEAM_ID'] == h_id]['TEAM_ABBREVIATION'].iloc[0]
            a_name = all_games[all_games['TEAM_ID'] == a_id]['TEAM_ABBREVIATION'].iloc[0]
            
            h, a = get_sigs(h_id), get_sigs(a_id)
            
            # Step 1: ML Prob (V1)
            ml_feats = ['PTS_DIFF_ROLL10', 'FG_PCT_DIFF_ROLL10', 'FG3_PCT_DIFF_ROLL10', 'REB_DIFF_ROLL10', 'AST_DIFF_ROLL10', 'STL_DIFF_ROLL10', 'BLK_DIFF_ROLL10', 'TOV_DIFF_ROLL10', 'PLUS_MINUS_DIFF_ROLL10']
            ml_input = {
                'PTS_DIFF_ROLL10': h['pts'] - a['pts'],
                'FG_PCT_DIFF_ROLL10': h['fg'] - a['fg'],
                'FG3_PCT_DIFF_ROLL10': h['fg3'] - a['fg3'],
                'REB_DIFF_ROLL10': h['reb'] - a['reb'],
                'AST_DIFF_ROLL10': h['ast'] - a['ast'],
                'STL_DIFF_ROLL10': h['stl'] - a['stl'],
                'BLK_DIFF_ROLL10': h['blk'] - a['blk'],
                'TOV_DIFF_ROLL10': h['tov'] - a['tov'],
                'PLUS_MINUS_DIFF_ROLL10': h['pm'] - a['pm']
            }
            p_ml = v1_ml.predict_proba(pd.DataFrame([ml_input]))[0][1]
            
            # Step 2: Spread Prob (V14)
            # features = ['SPREAD_LINE', 'math_edge', 'ml_prob', 'eff_diff', 'reb_diff', 'bounceback_sum']
            v14_input = {
                'SPREAD_LINE': -3.5, # Default scan
                'math_edge': (h['pm'] - a['pm']) + 2.5,
                'ml_prob': p_ml,
                'eff_diff': h['fg'] - a['fg'],
                'reb_diff': h['reb'] - a['reb'],
                'bounceback_sum': h['bb'] + a['bb']
            }
            p_v14 = v14_spread['model'].predict_proba(pd.DataFrame([v14_input])[v14_spread['features']])[0][1]
            
            recommendations.append({
                'matchup': f"{a_name} @ {h_name}",
                'p_ml': p_ml,
                'p_v14': p_v14
            })
            time.sleep(0.1)
        except: pass

    print(f"\n{'MATCHUP':<15} | {'ML V1 %':<10} | {'V14 COMMITTEE %'}")
    print("-" * 45)
    for r in sorted(recommendations, key=lambda x: x['p_v14'], reverse=True):
        print(f"{r['matchup']:<15} | {r['p_ml']:>9.1%} | {r['p_v14']:>14.1%}")

if __name__ == "__main__":
    final_v14_committee_scan()
