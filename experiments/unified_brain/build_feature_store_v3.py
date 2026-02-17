import pandas as pd
import numpy as np
import os
import joblib
from tqdm import tqdm

class TeamState:
    def __init__(self, team_id, window=10):
        self.team_id = team_id
        self.window = window
        self.last_game_date = None
        self.streak = 0 
        self.is_humil = 0
        self.history = {
            'PTS': [], 'FGA': [], 'FG_PCT': [], 'FG3_PCT': [],
            'REB': [], 'AST': [], 'TOV': [], 'PLUS_MINUS': [],
            'BLK': [], 'STL': [], 'OFF_EFF': []
        }
    
    def update(self, stats, game_date, won_game):
        self.last_game_date = game_date
        if won_game: self.streak = self.streak + 1 if self.streak > 0 else 1
        else: self.streak = self.streak - 1 if self.streak < 0 else -1
        
        self.is_humil = 1 if stats.get('PLUS_MINUS', 0) < -20 else 0

        for k in self.history.keys():
            val = stats.get(k, 0)
            if k == 'OFF_EFF' and stats.get('FGA', 0) > 0:
                val = stats['PTS'] / stats['FGA']
            self.history[k].append(val)
            if len(self.history[k]) > self.window: self.history[k].pop(0)
    
    def get_rolling_stats(self, current_date):
        if len(self.history['PTS']) < 1: return None
        stats = {f'R_{k}': np.mean(v) for k, v in self.history.items()}
        if self.last_game_date:
            days_rest = (current_date - self.last_game_date).days
            stats['REST_DAYS'] = min(days_rest, 7)
        else:
            stats['REST_DAYS'] = 3
        stats['STREAK'] = self.streak
        stats['IS_HUMIL'] = self.is_humil
        return stats

def build_feature_store_v3():
    print("--- 🏗️ PROJECT MANHATTAN: FEATURE STORE V3 (V14 COMPATIBLE) ---")
    
    # Load Models for feature injection
    ml_v1 = joblib.load("projects/nba_betting/models/moneyline_win_prob_v1.pkl")
    oddsmaker = joblib.load("projects/nba_betting/models/oddsmaker_v1.pkl")
    
    raw_df = pd.read_csv("projects/nba_betting/data/raw_games_2015_2024.csv")
    raw_df['GAME_DATE'] = pd.to_datetime(raw_df['GAME_DATE'])
    odds_df = pd.read_csv("projects/nba_betting/data/historical_odds.csv")
    odds_df['GAME_DATE'] = pd.to_datetime(odds_df['game_date'])
    
    raw_df['IS_HOME'] = raw_df['MATCHUP'].apply(lambda x: 1 if 'vs.' in x else 0)
    
    games_list = []
    grouped = raw_df.groupby('GAME_ID')
    for g_id, group in tqdm(grouped, desc="Grouping Games"):
        if len(group) != 2: continue
        h_rows = group[group['IS_HOME'] == 1]
        a_rows = group[group['IS_HOME'] == 0]
        if h_rows.empty or a_rows.empty: continue
        h, a = h_rows.iloc[0], a_rows.iloc[0]
        games_list.append({
            'GAME_ID': g_id, 'GAME_DATE': h['GAME_DATE'],
            'H_ID': h['TEAM_ID'], 'H_ABBR': h['TEAM_ABBREVIATION'],
            'A_ID': a['TEAM_ID'], 'A_ABBR': h['TEAM_ABBREVIATION'],
            'H_PTS': h['PTS'], 'A_PTS': a['PTS'], 'H_PM': h['PLUS_MINUS'],
            'h_stats': h.to_dict(), 'a_stats': a.to_dict()
        })
        
    games_df = pd.DataFrame(games_list).sort_values('GAME_DATE').reset_index(drop=True)
    final_df = games_df.merge(odds_df[['GAME_DATE', 'home_team_abbrev', 'line']], 
                             left_on=['GAME_DATE', 'H_ABBR'], right_on=['GAME_DATE', 'home_team_abbrev'], how='inner')
    final_df.rename(columns={'line': 'SPREAD_LINE'}, inplace=True)
    
    # Inject KNN Odds
    temp_spreads = final_df[['SPREAD_LINE']].rename(columns={'SPREAD_LINE': 'Spread'})
    final_df['SYNTHETIC_ML_HOME'] = oddsmaker.predict(temp_spreads)
    final_df['SYNTHETIC_ML_AWAY'] = oddsmaker.predict(temp_spreads * -1)
    
    print(f"Matched {len(final_df)} games.")
    
    team_states = {}
    dataset_rows = []
    ml_features = ['PTS_DIFF_ROLL10', 'FG_PCT_DIFF_ROLL10', 'FG3_PCT_DIFF_ROLL10', 'REB_DIFF_ROLL10', 'AST_DIFF_ROLL10', 'STL_DIFF_ROLL10', 'BLK_DIFF_ROLL10', 'TOV_DIFF_ROLL10', 'PLUS_MINUS_DIFF_ROLL10']

    for _, row in tqdm(final_df.iterrows(), total=len(final_df), desc="Generating Features"):
        h_id, a_id = row['H_ID'], row['A_ID']
        if h_id not in team_states: team_states[h_id] = TeamState(h_id)
        if a_id not in team_states: team_states[a_id] = TeamState(a_id)
        
        h_s = team_states[h_id].get_rolling_stats(row['GAME_DATE'])
        a_s = team_states[a_id].get_rolling_stats(row['GAME_DATE'])
        
        if h_s and a_s:
            # V1 ML Feature Logic
            ml_input = {
                'PTS_DIFF_ROLL10': h_s['R_PTS'] - a_s['R_PTS'],
                'FG_PCT_DIFF_ROLL10': h_s['R_FG_PCT'] - a_s['R_FG_PCT'],
                'FG3_PCT_DIFF_ROLL10': h_s['R_FG3_PCT'] - a_s['R_FG3_PCT'],
                'REB_DIFF_ROLL10': h_s['R_REB'] - a_s['R_REB'],
                'AST_DIFF_ROLL10': h_s['R_AST'] - a_s['R_AST'],
                'STL_DIFF_ROLL10': h_s['R_STL'] - a_s['R_STL'],
                'BLK_DIFF_ROLL10': h_s['R_BLK'] - a_s['R_BLK'],
                'TOV_DIFF_ROLL10': h_s['R_TOV'] - a_s['R_TOV'],
                'PLUS_MINUS_DIFF_ROLL10': h_s['R_PLUS_MINUS'] - a_s['R_PLUS_MINUS']
            }
            p_ml = ml_v1.predict_proba(pd.DataFrame([ml_input])[ml_features])[0][1]
            
            # V14 Committee Features
            # ['SPREAD_LINE', 'math_edge', 'ml_prob', 'eff_diff', 'reb_diff', 'bounceback_sum']
            v14_data = {
                'SPREAD_LINE': row['SPREAD_LINE'],
                'math_edge': (h_s['R_PLUS_MINUS'] - a_s['R_PLUS_MINUS']) + 2.5,
                'ml_prob': p_ml,
                'eff_diff': h_s['R_OFF_EFF'] - a_s['R_OFF_EFF'],
                'reb_diff': h_s['R_REB'] - a_s['R_REB'],
                'bounceback_sum': h_s['IS_HUMIL'] + a_s['IS_HUMIL']
            }
            
            # Generic V16 Features (Include all)
            feat_row = {
                'GAME_ID': row['GAME_ID'], 'GAME_DATE': row['GAME_DATE'],
                'SPREAD_LINE': row['SPREAD_LINE'], 'ML_PROB_V1': p_ml,
                'SYN_ML_H': row['SYNTHETIC_ML_HOME'], 'SYN_ML_A': row['SYNTHETIC_ML_AWAY'],
                'TARGET_PM': row['H_PM']
            }
            feat_row.update(v14_data)
            # Add raw rolling
            for k,v in h_s.items(): feat_row[f'H_{k}'] = v
            for k,v in a_s.items(): feat_row[f'A_{k}'] = v
            
            dataset_rows.append(feat_row)
            
        team_states[h_id].update(row['h_stats'], row['GAME_DATE'], row['H_PM'] > 0)
        team_states[a_id].update(row['a_stats'], row['GAME_DATE'], row['H_PM'] < 0)
        
    out_df = pd.DataFrame(dataset_rows)
    audit_start = pd.to_datetime("2023-10-01")
    train = out_df[out_df['GAME_DATE'] < audit_start]
    audit = out_df[out_df['GAME_DATE'] >= audit_start]
    
    out_dir = "projects/nba_betting/experiments/unified_brain/data"
    train.to_csv(f"{out_dir}/v14_features_train.csv", index=False)
    audit.to_csv(f"{out_dir}/v14_features_audit.csv", index=False)
    print("✅ V3 Feature Store Built.")

if __name__ == "__main__":
    build_feature_store_v3()
