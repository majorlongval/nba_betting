import pandas as pd
import numpy as np
import pickle
from nba_api.stats.endpoints import leaguegamefinder
import datetime

def analyze_hou_bos_alt_lines():
    print("--- 🔬 ALT-LINE DEEP DIVE: BOS @ HOU (V5.2) ---")
    
    # 1. Load Brain
    with open("projects/nba_betting/models/nba_spread_brain_v5.pkl", "rb") as f:
        v5 = pickle.load(f)
    
    # 2. Get Live Signals
    h_id, a_id = 1610612745, 1610612738 # HOU, BOS
    finder = leaguegamefinder.LeagueGameFinder(season_type_nullable='Regular Season', league_id_nullable='00')
    all_games = finder.get_data_frames()[0]
    
    def get_signals(team_id):
        team_games = all_games[all_games['TEAM_ID'] == team_id].sort_values('GAME_DATE', ascending=False)
        l10 = team_games.head(10)
        last_game_date = pd.to_datetime(team_games.iloc[0]['GAME_DATE'])
        return {
            'pm': l10['PLUS_MINUS'].mean(),
            'pts': l10['PTS'].mean(),
            'fga': l10['FGA'].mean(),
            'reb': l10['REB'].mean(),
            'tov': l10['TOV'].mean(),
            'ft': l10['FT_PCT'].mean(),
            'fg3': l10['FG3_PCT'].mean(),
            'b2b': 1 if (pd.to_datetime(datetime.datetime.now().date()) - last_game_date).days == 1 else 0,
            'humil': 1 if team_games.iloc[0]['PLUS_MINUS'] < -20 else 0
        }

    h, a = get_signals(h_id), get_signals(a_id)
    base_input = {
        'math_edge_base': (h['pm'] - a['pm']) + 2.5,
        'eff_diff': (h['pts']/h['fga']) - (a['pts']/a['fga']),
        'reb_diff': h['reb'] - a['reb'],
        'tov_diff': h['tov'] - a['tov'],
        'closer_diff': h['ft'] - a['ft'],
        'rest_sum': h['b2b'] + a['b2b'],
        'humil_sum': h['humil'] + a['humil'],
        'pace_avg': (h['fga'] + a['fga']) / 2,
        'fg3_diff': h['fg3'] - a['fg3']
    }
    
    # 3. Sweep Lines from Screenshot
    # Houston Lines: -1.5, -2.5, -3.5, -4.5, -5.5, -6.5, -7.5
    alt_odds = {
        -7.5: 2.25,
        -6.5: 2.15,
        -5.5: 2.00,
        -4.5: 1.87,
        -3.5: 1.73,
        -2.5: 1.63,
        -1.5: 1.56
    }
    
    print(f"\n{'HOUSTON LINE':<15} | {'WIN % (V5.2)':<10} | {'KELLY % (0.25x)'} | {'STAKE'}")
    print("-" * 65)
    
    bankroll = 105.50
    fractional_kelly = 0.25
    
    for line, odds in alt_odds.items():
        v5_input = base_input.copy()
        v5_input['SPREAD_LINE'] = float(line)
        v5_input['math_edge'] = base_input['math_edge_base']
        
        # Predicted probability
        p = v5['model'].predict_proba(pd.DataFrame([v5_input])[v5['features']])[0][1]
        
        # Kelly
        b = odds - 1
        q = 1 - p
        f_star = (b * p - q) / b
        
        if f_star > 0:
            applied = f_star * fractional_kelly
            stake = bankroll * applied
            verdict = f"{applied:>15.1%} | ${stake:>8.2f}"
        else:
            verdict = f"{'PASS':>15} | $    0.00"
            
        print(f"{line:>+5}           | {p:>10.1%} | {verdict}")

if __name__ == "__main__":
    analyze_hou_bos_alt_lines()
