import pandas as pd
import numpy as np
import pickle
import time
from nba_api.stats.endpoints import leaguegamefinder, scoreboardv2
import datetime

def full_slate_v14_sweep():
    print("--- 🏛️ NBA WAR ROOM: FULL SLATE V14 SPREAD SCAN ---")
    
    # 1. Load models
    with open('projects/nba_betting/models/moneyline_win_prob_v1.pkl', 'rb') as f:
        v1_ml = pickle.load(f)
    with open('projects/nba_betting/models/master_brain_v14_committee.pkl', 'rb') as f:
        v14 = pickle.load(f)
        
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
            'id': team_id,
            'pm': l10['PLUS_MINUS'].mean(),
            'fg': l10['FG_PCT'].mean(),
            'reb': l10['REB'].mean(),
            'pts': l10['PTS'].mean(),
            'fga': l10['FGA'].mean(),
            'tov': l10['TOV'].mean(),
            'fg3': l10['FG3_PCT'].mean(),
            'ast': l10['AST'].mean(),
            'stl': l10['STL'].mean(),
            'blk': l10['BLK'].mean(),
            'bb': 1 if team_games.iloc[0]['PLUS_MINUS'] < -20 else 0
        }

    results = []
    print(f"Scanning {len(slate)} games for 'Glitch' Alt-Lines...")
    
    for _, game in slate.iterrows():
        h_id, a_id = game['HOME_TEAM_ID'], game['VISITOR_TEAM_ID']
        h_name = all_games[all_games['TEAM_ID'] == h_id]['TEAM_ABBREVIATION'].iloc[0]
        a_name = all_games[all_games['TEAM_ID'] == a_id]['TEAM_ABBREVIATION'].iloc[0]
        
        try:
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
            
            # Step 2: Alt-Line Sweep (-15 to +15)
            best_conf = 0
            best_line = None
            
            for line in np.arange(-15, 16, 1):
                v14_input = {
                    'SPREAD_LINE': float(line),
                    'math_edge': (h['pm'] - a['pm']) + 2.5,
                    'ml_prob': p_ml,
                    'eff_diff': h['fg'] - a['fg'],
                    'reb_diff': h['reb'] - a['reb'],
                    'bounceback_sum': h['bb'] + a['bb']
                }
                p_v14 = v14['model'].predict_proba(pd.DataFrame([v14_input])[v14['features']])[0][1]
                
                if p_v14 > best_conf:
                    best_conf = p_v14
                    best_line = line
            
            results.append({
                'matchup': f"{a_name} @ {h_name}",
                'best_line': best_line,
                'confidence': best_conf
            })
            time.sleep(0.1)
        except: pass

    print("\n" + "="*55)
    print(f"{'MATCHUP':<15} | {'OPTIMAL LINE':<12} | {'V14 CONF'}")
    print("-" * 55)
    for r in sorted(results, key=lambda x: x['confidence'], reverse=True):
        mark = "🚀 SNIPER" if r['confidence'] >= 0.65 else "✅ SHARP" if r['confidence'] >= 0.56 else "PASS"
        print(f"{r['matchup']:<15} | {r['best_line']:>+5}        | {r['confidence']:>7.1%} {mark}")

if __name__ == "__main__":
    full_slate_v14_sweep()
