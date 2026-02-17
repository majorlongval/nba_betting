import pandas as pd
import numpy as np
import pickle
from nba_api.stats.endpoints import leaguegamefinder

def check_v14_penalty():
    print("--- 🔬 V14 STAR-OUT PENALTY SIMULATION ---")
    
    with open('projects/nba_betting/models/master_brain_v14_committee.pkl', 'rb') as f:
        v14 = pickle.load(f)
    
    # Knicks (1610612752) vs Nuggets (1610612743)
    finder = leaguegamefinder.LeagueGameFinder(season_type_nullable='Regular Season', league_id_nullable='00')
    all_games = finder.get_data_frames()[0]
    
    h_l10 = all_games[all_games['TEAM_ID'] == 1610612752].head(10)
    a_l10 = all_games[all_games['TEAM_ID'] == 1610612743].head(10)
    
    # Base Stats
    h_pm, a_pm = h_l10['PLUS_MINUS'].mean(), a_l10['PLUS_MINUS'].mean()
    h_fg, a_fg = h_l10['FG_PCT'].mean(), a_l10['FG_PCT'].mean()
    h_reb, a_reb = h_l10['REB'].mean(), a_l10['REB'].mean()
    h_bb = 1 if h_l10.iloc[0]['PLUS_MINUS'] < -20 else 0
    a_bb = 1 if a_l10.iloc[0]['PLUS_MINUS'] < -20 else 0
    
    # 1. SCENARIO: HART IS ACTIVE
    base_input = {
        'SPREAD_LINE': 9.5, 
        'math_edge': (h_pm - a_pm) + 2.5,
        'ml_prob': 0.781,
        'eff_diff': h_fg - a_fg,
        'reb_diff': h_reb - a_reb,
        'bounceback_sum': h_bb + a_bb
    }
    
    prob_active = v14['model'].predict_proba(pd.DataFrame([base_input])[v14['features']])[0][1]
    
    # 2. SCENARIO: HART IS OUT (-4.5 point penalty to math edge, -16% to ML prob)
    penalty_input = base_input.copy()
    penalty_input['math_edge'] = base_input['math_edge'] - 4.5
    penalty_input['ml_prob'] = 0.620 # From our earlier pivot calc
    penalty_input['reb_diff'] = base_input['reb_diff'] - 3.0 # Hart is an elite rebounder
    
    prob_out = v14['model'].predict_proba(pd.DataFrame([penalty_input])[v14['features']])[0][1]
    
    print(f"Hart ACTIVE | Conf: {prob_active:.1%}")
    print(f"Hart OUT    | Conf: {prob_out:.1%}")

if __name__ == "__main__":
    check_v14_penalty()
