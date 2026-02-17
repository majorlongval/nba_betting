import pandas as pd
import numpy as np
import pickle
import time
from nba_api.stats.endpoints import leaguegamefinder, scoreboardv2
import datetime

def predict_tonight_v7():
    print("--- 🏛️ NBA WAR ROOM: STACKED BRAIN V7 SCAN ---")
    
    # 1. Load Models
    with open('projects/nba_betting/models/moneyline_win_prob_v1.pkl', 'rb') as f:
        v1_ml = pickle.load(f)
    with open('projects/nba_betting/models/master_brain_v7_stacked.pkl', 'rb') as f:
        v7_brain = pickle.load(f)
    
    v7_model, v7_scaler, v7_features = v7_brain['model'], v7_brain['scaler'], v7_brain['features']
    
    # 2. Fetch Slate
    today = datetime.datetime.now().strftime('%Y-%m-%d')
    sb = scoreboardv2.ScoreboardV2(game_date=today)
    slate = sb.get_data_frames()[0]
    
    if len(slate) == 0:
        print("No games found for today.")
        return

    finder = leaguegamefinder.LeagueGameFinder(season_type_nullable='Regular Season', league_id_nullable='00')
    all_games = finder.get_data_frames()[0]
    all_games['GAME_DATE'] = pd.to_datetime(all_games['GAME_DATE'])
    
    def get_team_rolling(team_id):
        team_games = all_games[all_games['TEAM_ID'] == team_id].sort_values('GAME_DATE', ascending=False).head(10)
        return {
            'PTS': team_games['PTS'].mean(),
            'FGA': team_games['FGA'].mean(),
            'FG_PCT': team_games['FG_PCT'].mean(),
            'FG3_PCT': team_games['FG3_PCT'].mean(),
            'REB': team_games['REB'].mean(),
            'AST': team_games['AST'].mean(),
            'STL': team_games['STL'].mean(),
            'BLK': team_games['BLK'].mean(),
            'TOV': team_games['TOV'].mean(),
            'PLUS_MINUS': team_games['PLUS_MINUS'].mean()
        }

    ml_feats = ['PTS_DIFF_ROLL10', 'FG_PCT_DIFF_ROLL10', 'FG3_PCT_DIFF_ROLL10', 
                'REB_DIFF_ROLL10', 'AST_DIFF_ROLL10', 'STL_DIFF_ROLL10', 
                'BLK_DIFF_ROLL10', 'TOV_DIFF_ROLL10', 'PLUS_MINUS_DIFF_ROLL10']

    recommendations = []
    print(f"Scanning {len(slate)} games...")
    
    for _, game in slate.iterrows():
        h_id, a_id = game['HOME_TEAM_ID'], game['VISITOR_TEAM_ID']
        try:
            h_name = all_games[all_games['TEAM_ID'] == h_id]['TEAM_ABBREVIATION'].iloc[0]
            a_name = all_games[all_games['TEAM_ID'] == a_id]['TEAM_ABBREVIATION'].iloc[0]
            
            h = get_team_rolling(h_id)
            a = get_team_rolling(a_id)
            
            # A. Calculate ML Probability (The Stacked Feature)
            ml_input = {
                'PTS_DIFF_ROLL10': h['PTS'] - a['PTS'],
                'FG_PCT_DIFF_ROLL10': h['FG_PCT'] - a['FG_PCT'],
                'FG3_PCT_DIFF_ROLL10': h['FG3_PCT'] - a['FG3_PCT'],
                'REB_DIFF_ROLL10': h['REB'] - a['REB'],
                'AST_DIFF_ROLL10': h['AST'] - a['AST'],
                'STL_DIFF_ROLL10': h['STL'] - a['STL'],
                'BLK_DIFF_ROLL10': h['BLK'] - a['BLK'],
                'TOV_DIFF_ROLL10': h['TOV'] - a['TOV'],
                'PLUS_MINUS_DIFF_ROLL10': h['PLUS_MINUS'] - a['PLUS_MINUS']
            }
            ml_prob = v1_ml.predict_proba(pd.DataFrame([ml_input]))[0][1]
            
            # B. Prepare V7 Input
            # features = ['line', 'ml_win_prob', 'eff_diff', 'reb_diff', 'tov_diff', 'PLUS_MINUS_ROLL10_HOME', 'PLUS_MINUS_ROLL10_AWAY']
            v7_input = {
                'line': -3.5, # Default HCA proxy for scan
                'ml_win_prob': ml_prob,
                'eff_diff': h['FG_PCT'] - a['FG_PCT'],
                'reb_diff': h['REB'] - a['REB'],
                'tov_diff': h['TOV'] - a['TOV'],
                'PLUS_MINUS_ROLL10_HOME': h['PLUS_MINUS'],
                'PLUS_MINUS_ROLL10_AWAY': a['PLUS_MINUS']
            }
            
            X_v7 = v7_scaler.transform(pd.DataFrame([v7_input])[v7_features])
            v7_conf = v7_model.predict_proba(X_v7)[0][1]
            
            recommendations.append({
                'matchup': f"{a_name} @ {h_name}",
                'ml_prob': ml_prob,
                'v7_conf': v7_conf
            })
            time.sleep(0.2)
        except Exception as e:
            print(f"Error: {e}")

    print("\n" + "="*55)
    print(f"{'MATCHUP':<15} | {'ML PROB':<10} | {'V7 SPREAD CONF'}")
    print("-" * 55)
    for rec in sorted(recommendations, key=lambda x: x['v7_conf'], reverse=True):
        print(f"{rec['matchup']:<15} | {rec['ml_prob']:>9.1%} | {rec['v7_conf']:>14.1%}")

if __name__ == "__main__":
    predict_tonight_v7()
