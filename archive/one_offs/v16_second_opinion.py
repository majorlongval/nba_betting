import pandas as pd
import numpy as np
import joblib
import os
from nba_api.stats.endpoints import leaguegamefinder

def second_opinion():
    print("--- 🧠 V16 SECOND OPINION SCAN ---")
    m = joblib.load('projects/nba_betting/experiments/unified_brain/v16_full.pkl')
    model, scaler, features = m['model'], m['scaler'], m['features']
    
    # Simple current rolling stats fetch (for tonight's matchups)
    finder = leaguegamefinder.LeagueGameFinder(season_type_nullable='Regular Season', league_id_nullable='00')
    all_games = finder.get_data_frames()[0]
    all_games['GAME_DATE'] = pd.to_datetime(all_games['GAME_DATE'])
    
    def get_sigs(team_abbr):
        t_id = all_games[all_games['TEAM_ABBREVIATION'] == team_abbr]['TEAM_ID'].iloc[0]
        team_games = all_games[all_games['TEAM_ID'] == t_id].sort_values('GAME_DATE', ascending=False)
        l10 = team_games.head(10)
        last_date = team_games.iloc[0]['GAME_DATE']
        days_rest = (pd.Timestamp.now() - last_date).days
        return {
            'PTS': l10['PTS'].mean(), 'FGA': l10['FGA'].mean(), 'FG_PCT': l10['FG_PCT'].mean(),
            'FG3_PCT': l10['FG3_PCT'].mean(), 'REB': l10['REB'].mean(), 'AST': l10['AST'].mean(),
            'TOV': l10['TOV'].mean(), 'PM': l10['PLUS_MINUS'].mean(), 
            'OFF_EFF': (l10['PTS'].sum() / l10['FGA'].sum()),
            'rest': min(days_rest, 7), 'b2b': 1 if days_rest == 1 else 0,
            'streak': 1 # Dummy for quick check
        }

    # Matchups from Feb 6
    matchups = [
        ('MIA', 'BOS', -6.5),
        ('MEM', 'POR', -7.5),
        ('SAC', 'LAC', -3.5), # SAC is +3.5
        ('NOP', 'MIN', -10.5)
    ]
    
    for away, home, spread in matchups:
        try:
            h = get_sigs(home)
            a = get_sigs(away)
            
            # Reconstruct V16 Input row
            input_data = {
                'SPREAD_LINE': spread,
                'SYNTHETIC_ML_HOME': 1.50, # Dummy
                'SYNTHETIC_ML_AWAY': 2.50, # Dummy
                'HOME_R_PTS': h['PTS'], 'HOME_R_FGA': h['FGA'], 'HOME_R_FG_PCT': h['FG_PCT'], 'HOME_R_FG3_PCT': h['FG3_PCT'],
                'HOME_R_REB': h['REB'], 'HOME_R_AST': h['AST'], 'HOME_R_TOV': h['TOV'], 'HOME_R_PLUS_MINUS': h['PM'],
                'HOME_R_OFF_EFF': h['OFF_EFF'], 'HOME_REST_DAYS': h['rest'], 'HOME_IS_B2B': h['b2b'], 'HOME_STREAK': h['streak'],
                'AWAY_R_PTS': a['PTS'], 'AWAY_R_FGA': a['FGA'], 'AWAY_R_FG_PCT': a['FG_PCT'], 'AWAY_R_FG3_PCT': a['FG3_PCT'],
                'AWAY_R_REB': a['REB'], 'AWAY_R_AST': a['AST'], 'AWAY_R_TOV': a['TOV'], 'AWAY_R_PLUS_MINUS': a['PM'],
                'AWAY_R_OFF_EFF': a['OFF_EFF'], 'AWAY_REST_DAYS': a['rest'], 'AWAY_IS_B2B': a['b2b'], 'AWAY_STREAK': a['streak'],
                'DIFF_PTS': h['PTS'] - a['PTS'], 'DIFF_EFF': h['OFF_EFF'] - a['OFF_EFF'], 'DIFF_PM': h['PM'] - a['PM'],
                'DIFF_REST': h['rest'] - a['rest'], 'DIFF_STREAK': 0
            }
            
            X = pd.DataFrame([input_data])[features]
            X_scaled = scaler.transform(X)
            pred_margin = model.predict(X_scaled)[0]
            
            edge = pred_margin + spread
            verdict = "STAY" if abs(edge) > 1.0 else "CASH OUT"
            print(f"{away} @ {home}: V16 Margin={pred_margin:+.1f} | Edge={edge:+.1f} | Verdict: {verdict}")
        except Exception as e:
            print(f"Error {away}@{home}: {e}")

if __name__ == "__main__":
    second_opinion()
