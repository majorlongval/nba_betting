import pandas as pd
import numpy as np
import pickle
import time
from nba_api.stats.endpoints import leaguegamefinder, scoreboardv2
import datetime

def predict_alt_lines_v5():
    print("--- 🏛️ NBA WAR ROOM: SPREAD BRAIN V5 (ALT-LINE SIMULATOR) ---")
    
    # 1. Load V5 Brain
    with open("projects/nba_betting/models/nba_spread_brain_v5.pkl", "rb") as f:
        brain = pickle.load(f)
    model, scaler, features = brain['model'], brain['scaler'], brain['features']
    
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
    
    def get_team_signals(team_id):
        team_games = all_games[all_games['TEAM_ID'] == team_id].sort_values('GAME_DATE', ascending=False)
        last_10 = team_games.head(10)
        return {
            'pm': last_10['PLUS_MINUS'].mean(),
            'pts': last_10['PTS'].mean(),
            'fga': last_10['FGA'].mean(),
            'reb': last_10['REB'].mean(),
            'tov': last_10['TOV'].mean(),
            'ft': last_10['FT_PCT'].mean(),
            'fg3': last_10['FG3_PCT'].mean(),
            'b2b': 1 if (pd.to_datetime(today) - team_games.iloc[0]['GAME_DATE']).days == 1 else 0,
            'humil': 1 if team_games.iloc[0]['PLUS_MINUS'] < -20 else 0
        }

    print(f"Scanning {len(slate)} games with Alt-Line Simulation...")
    results = []
    
    for _, game in slate.iterrows():
        h_id, a_id = game['HOME_TEAM_ID'], game['VISITOR_TEAM_ID']
        h_name = all_games[all_games['TEAM_ID'] == h_id]['TEAM_ABBREVIATION'].iloc[0]
        a_name = all_games[all_games['TEAM_ID'] == a_id]['TEAM_ABBREVIATION'].iloc[0]
        
        try:
            h, a = get_team_signals(h_id), get_team_signals(a_id)
            
            # Base data (constant for all alt-lines)
            base_input = {
                'math_edge_base': (h['pm'] - a['pm']) + 2.5,
                'eff_diff': (h['pts']/h['fga']) - (a['pts']/a['fga']),
                'reb_diff': h['reb'] - a['reb'],
                'pts_diff': h['pts'] - a['pts'],
                'tov_diff': h['tov'] - a['tov'],
                'closer_diff': h['ft'] - a['ft'],
                'rest_sum': h['b2b'] + a['b2b'],
                'humil_sum': h['humil'] + a['humil'],
                'pace_avg': (h['fga'] + a['fga']) / 2,
                'fg3_diff': h['fg3'] - a['fg3']
            }
            
            # Sweep Alt-Lines (-15 to +15)
            best_alt = None
            best_conf = 0
            
            for alt in np.arange(-15, 16, 1):
                input_data = base_input.copy()
                input_data['SPREAD_LINE'] = alt
                # math_edge in model was trained as (h_r_pm - a_r_pm) + 2.5
                # It does NOT include the spread. Correcting the input misalignment.
                input_data['math_edge'] = base_input['math_edge_base']
                
                X = pd.DataFrame([input_data])[features]
                conf = model.predict_proba(scaler.transform(X))[0][1]
                
                # We want the "least aggressive" line that still hits 85% confidence
                if conf >= 0.85:
                    if best_alt is None or alt > best_alt: # 'higher' spread is safer/better for us
                        best_alt = alt
                        best_conf = conf
            
            results.append({
                'matchup': f"{a_name} @ {h_name}",
                'best_alt': best_alt,
                'confidence': best_conf
            })
            time.sleep(0.2)
        except Exception as e:
            print(f"Error: {e}")

    print("\n" + "="*55)
    print(f"{'MATCHUP':<15} | {'OPTIMAL ALT-LINE':<15} | {'CONFIDENCE'}")
    print("-" * 55)
    for res in sorted(results, key=lambda x: x['confidence'], reverse=True):
        line_str = f"{res['best_alt']:+}" if res['best_alt'] is not None else "NO VALUE"
        conf_str = f"{res['confidence']:.3f}" if res['best_alt'] is not None else "---"
        print(f"{res['matchup']:<15} | {line_str:<15} | {conf_str}")

if __name__ == "__main__":
    predict_alt_lines_v5()
