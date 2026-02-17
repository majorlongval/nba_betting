import pandas as pd
import json
import sys
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from nba_api.stats.endpoints import leaguegamefinder
import numpy as np

# 1. Load the Calibrated V3 Model
m = joblib.load('projects/nba_betting/models/deep_memory_v3_ENSEMBLE.pkl')
model_nn, model_xgb = m['model_nn'], m['model_xgb']
platt_nn, platt_xgb = m['platt_nn'], m['platt_xgb']
scaler, features = m['scaler'], m['features']

# 2. Expert counts from Action Network (manually parsed from snapshot)
# Toronto: 2 picks, Minnesota: 2 picks, Boston: 1 pick
experts = {'TOR': 2, 'MIN': 2, 'BOS': 1}

# 3. Slate for Feb 8
slate = [
    {'h': 'TOR', 'a': 'IND', 'h_id': 1610612761, 'a_id': 1610612754, 'h_gap': 10.0, 'a_gap': 35.1},
    {'h': 'MIN', 'a': 'LAC', 'h_id': 1610612750, 'a_id': 1610612746, 'h_gap': 0.0, 'a_gap': 50.0},
    {'h': 'BOS', 'a': 'NYK', 'h_id': 1610612738, 'a_id': 1610612752, 'h_gap': 26.9, 'a_gap': 5.0}
]

finder = leaguegamefinder.LeagueGameFinder(season_type_nullable='Regular Season', league_id_nullable='00')
all_games = finder.get_data_frames()[0]
all_games['GAME_DATE'] = pd.to_datetime(all_games['GAME_DATE'])

def get_fingerprint(team_id):
    team_games = all_games[all_games['TEAM_ID'] == team_id].sort_values('GAME_DATE', ascending=False)
    last_10 = team_games.head(10)
    stats = {}
    for col in ['MIN', 'FGM', 'FGA', 'FG_PCT', 'FG3M', 'FG3A', 'FG3_PCT', 'FTM', 'FTA', 'FT_PCT', 'OREB', 'DREB', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'PF', 'PTS', 'PLUS_MINUS']:
        stats[f'r_{col}'] = last_10[col].mean()
    return stats

results = []
for game in slate:
    h_f = get_fingerprint(game['h_id'])
    a_f = get_fingerprint(game['a_id'])
    row = {}
    for k, v in h_f.items(): row[f'h_{k}'] = v
    for k, v in a_f.items(): row[f'a_{k}'] = v
    row['h_star_gap'] = game['h_gap'] * 0.2
    row['a_star_gap'] = game['a_gap'] * 0.2
    row['star_gap_diff'] = row['h_star_gap'] - row['a_star_gap']
    row['days_into_season'] = 110 # approx
    
    X_scaled = scaler.transform(pd.DataFrame([row])[features])
    p_nn = platt_nn.predict_proba(model_nn.predict_proba(X_scaled)[:, 1].reshape(-1, 1))[0][1]
    p_xgb = platt_xgb.predict_proba(model_xgb.predict_proba(X_scaled)[:, 1].reshape(-1, 1))[0][1]
    
    avg_prob = (p_nn + p_xgb) / 2
    side = game['h'] if avg_prob > 0.5 else game['a']
    prob = avg_prob if avg_prob > 0.5 else (1 - avg_prob)
    
    results.append({
        'matchup': f"{game['a']}@{game['h']}", 
        'pick': side, 
        'prob': prob, 
        'experts': experts.get(side, 0)
    })

print(json.dumps(results))
