import pandas as pd
import numpy as np
import pickle
import time
from nba_api.stats.endpoints import leaguegamefinder, scoreboardv2
import datetime

def predict_ml_tonight():
    print("--- 🏛️ NBA WAR ROOM: TONIGHT'S MONEYLINE SCAN ---")
    
    # 1. Load ML Model
    with open('projects/nba_betting/models/moneyline_win_prob_v1.pkl', 'rb') as f:
        model = pickle.load(f)
    
    # 2. Fetch Slate
    today = datetime.datetime.now().strftime('%Y-%m-%d')
    sb = scoreboardv2.ScoreboardV2(game_date=today)
    slate = sb.get_data_frames()[0]
    
    if len(slate) == 0:
        print("No games found for today.")
        return

    # 3. Process Signals
    finder = leaguegamefinder.LeagueGameFinder(season_type_nullable='Regular Season', league_id_nullable='00')
    all_games = finder.get_data_frames()[0]
    all_games['GAME_DATE'] = pd.to_datetime(all_games['GAME_DATE'])
    
    def get_team_rolling(team_id):
        team_games = all_games[all_games['TEAM_ID'] == team_id].sort_values('GAME_DATE', ascending=False).head(10)
        return {
            'PTS': team_games['PTS'].mean(),
            'FG_PCT': team_games['FG_PCT'].mean(),
            'FG3_PCT': team_games['FG3_PCT'].mean(),
            'REB': team_games['REB'].mean(),
            'AST': team_games['AST'].mean(),
            'STL': team_games['STL'].mean(),
            'BLK': team_games['BLK'].mean(),
            'TOV': team_games['TOV'].mean(),
            'PLUS_MINUS': team_games['PLUS_MINUS'].mean()
        }

    features = ['PTS_DIFF_ROLL10', 'FG_PCT_DIFF_ROLL10', 'FG3_PCT_DIFF_ROLL10', 
                'REB_DIFF_ROLL10', 'AST_DIFF_ROLL10', 'STL_DIFF_ROLL10', 
                'BLK_DIFF_ROLL10', 'TOV_DIFF_ROLL10', 'PLUS_MINUS_DIFF_ROLL10']

    recommendations = []
    for _, game in slate.iterrows():
        h_id, a_id = game['HOME_TEAM_ID'], game['VISITOR_TEAM_ID']
        h_name = all_games[all_games['TEAM_ID'] == h_id]['TEAM_ABBREVIATION'].iloc[0]
        a_name = all_games[all_games['TEAM_ID'] == a_id]['TEAM_ABBREVIATION'].iloc[0]
        
        try:
            h = get_team_rolling(h_id)
            a = get_team_rolling(a_id)
            
            diffs = {f'{k}_DIFF_ROLL10': h[k] - a[k] for k in h.keys()}
            X = pd.DataFrame([diffs])[features]
            
            # XGBoost predict_proba
            win_prob = model.predict_proba(X)[0][1]
            
            recommendations.append({
                'matchup': f"{a_name} @ {h_name}",
                'win_prob': round(win_prob, 3)
            })
            time.sleep(0.2)
        except Exception as e:
            print(f"Error: {e}")

    print("\n" + "="*45)
    print(f"{'MATCHUP':<15} | {'WIN PROB':<10} | {'VERDICT'}")
    print("-" * 45)
    for rec in sorted(recommendations, key=lambda x: x['win_prob'], reverse=True):
        # ROI Logic: ML models often yield highest revenue at lower thresholds (~55-60%) 
        # because the favorite winning is more predictable than covering a spread.
        verdict = "STRONG" if rec['win_prob'] > 0.65 else "LEAN" if rec['win_prob'] > 0.55 else "DOG"
        print(f"{rec['matchup']:<15} | {rec['win_prob']:<10.3f} | {verdict}")

if __name__ == "__main__":
    predict_ml_tonight()
