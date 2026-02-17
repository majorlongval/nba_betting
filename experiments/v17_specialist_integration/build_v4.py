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
        self.last_opponent = None
        self.last_is_home = None
        self.last_wl = None
        self.streak = 0 
        self.is_humil = 0
        self.history = {
            'PTS': [], 'FGA': [], 'FG_PCT': [], 'FG3_PCT': [],
            'REB': [], 'AST': [], 'TOV': [], 'PLUS_MINUS': [],
            'OFF_EFF': []
        }
    
    def update(self, stats, game_date, won_game, opponent_id, is_home):
        self.last_game_date = game_date
        self.last_opponent = opponent_id
        self.last_is_home = is_home
        self.last_wl = 'W' if won_game else 'L'
        
        if won_game:
            self.streak = self.streak + 1 if self.streak > 0 else 1
        else:
            self.streak = self.streak - 1 if self.streak < 0 else -1
        
        self.is_humil = 1 if stats.get('PLUS_MINUS', 0) < -20 else 0

        for k in self.history.keys():
            val = stats.get(k, 0)
            if k == 'OFF_EFF' and stats.get('FGA', 0) > 0:
                val = stats['PTS'] / stats['FGA']
            self.history[k].append(val)
            if len(self.history[k]) > self.window:
                self.history[k].pop(0)
    
    def get_rolling_stats(self, current_date, current_opponent, current_is_home):
        if len(self.history['PTS']) < 1: return None
        
        stats = {f'R_{k}': np.mean(v) for k, v in self.history.items()}
        
        # Rest & B2B
        if self.last_game_date:
            days_rest = (current_date - self.last_game_date).days
            stats['REST_DAYS'] = min(days_rest, 7)
            stats['IS_B2B'] = 1 if days_rest == 1 else 0
        else:
            stats['REST_DAYS'] = 3
            stats['IS_B2B'] = 0
            
        stats['STREAK'] = self.streak
        stats['IS_HUMIL'] = self.is_humil
        
        # MINI-SERIES SPECIALIST SIGNAL
        # Logic: Rematch in same venue within 4 days where we lost G1
        is_rematch = (current_opponent == self.last_opponent) and (current_is_home == self.last_is_home)
        within_time = False
        if self.last_game_date:
            within_time = (current_date - self.last_game_date).days <= 4
            
        stats['IS_SERIES_BOUNCEBACK'] = 1 if (is_rematch and within_time and self.last_wl == 'L') else 0
        
        return stats

def build_feature_store_v4():
    print("--- 🏗️ PROJECT MANHATTAN: FEATURE STORE V4 (SPECIALIST INTEGRATION) ---")
    
    # 1. Load Data
    raw_df = pd.read_csv("projects/nba_betting/data/raw_games_2015_2024.csv")
    raw_df['GAME_DATE'] = pd.to_datetime(raw_df['GAME_DATE'])
    odds_df = pd.read_csv("projects/nba_betting/data/historical_odds.csv")
    odds_df['GAME_DATE'] = pd.to_datetime(odds_df['game_date'])
    oddsmaker = joblib.load("projects/nba_betting/models/oddsmaker_v1.pkl")
    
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
            'A_ID': a['TEAM_ID'], 'A_ABBR': a['TEAM_ABBREVIATION'],
            'H_PTS': h['PTS'], 'A_PTS': a['PTS'], 'H_PM': h['PLUS_MINUS'],
            'h_stats': h.to_dict(), 'a_stats': a.to_dict()
        })
        
    final_df = pd.DataFrame(games_list).sort_values('GAME_DATE').reset_index(drop=True)
    
    # Merge Odds
    final_df = final_df.merge(odds_df[['GAME_DATE', 'home_team_abbrev', 'line']], 
                             left_on=['GAME_DATE', 'H_ABBR'], right_on=['GAME_DATE', 'home_team_abbrev'], how='inner')
    final_df.rename(columns={'line': 'SPREAD_LINE'}, inplace=True)
    
    # Inject KNN Odds
    temp_spreads = final_df[['SPREAD_LINE']].rename(columns={'SPREAD_LINE': 'Spread'})
    final_df['SYNTHETIC_ML_HOME'] = oddsmaker.predict(temp_spreads)
    final_df['SYNTHETIC_ML_AWAY'] = oddsmaker.predict(temp_spreads * -1)
    
    team_states = {}
    dataset_rows = []
    
    for _, row in tqdm(final_df.iterrows(), total=len(final_df), desc="Generating Features"):
        h_id, a_id = row['H_ID'], row['A_ID']
        if h_id not in team_states: team_states[h_id] = TeamState(h_id)
        if a_id not in team_states: team_states[a_id] = TeamState(a_id)
        
        h_s = team_states[h_id].get_rolling_stats(row['GAME_DATE'], a_id, True)
        a_s = team_states[a_id].get_rolling_stats(row['GAME_DATE'], h_id, False)
        
        if h_s and a_s:
            feat_row = {
                'GAME_ID': row['GAME_ID'], 'GAME_DATE': row['GAME_DATE'],
                'SPREAD_LINE': row['SPREAD_LINE'],
                'SYN_ML_H': row['SYNTHETIC_ML_HOME'], 'SYN_ML_A': row['SYNTHETIC_ML_AWAY'],
                'TARGET_PM': row['H_PM']
            }
            # Add context features
            for k,v in h_s.items(): feat_row[f'H_{k}'] = v
            for k,v in a_s.items(): feat_row[f'A_{k}'] = v
            
            # Add differentials
            feat_row['DIFF_PTS'] = h_s['R_PTS'] - a_s['R_PTS']
            feat_row['DIFF_EFF'] = h_s['R_OFF_EFF'] - a_s['R_OFF_EFF']
            feat_row['DIFF_PM']  = h_s['R_PLUS_MINUS'] - a_s['R_PLUS_MINUS']
            feat_row['DIFF_REST'] = h_s['REST_DAYS'] - a_s['REST_DAYS']
            
            dataset_rows.append(feat_row)
            
        team_states[h_id].update(row['h_stats'], row['GAME_DATE'], row['H_PM'] > 0, a_id, True)
        team_states[a_id].update(row['a_stats'], row['GAME_DATE'], row['H_PM'] < 0, h_id, False)
        
    out_df = pd.DataFrame(dataset_rows)
    audit_start = pd.to_datetime("2023-10-01")
    train = out_df[out_df['GAME_DATE'] < audit_start]
    audit = out_df[out_df['GAME_DATE'] >= audit_start]
    
    out_dir = "projects/nba_betting/experiments/v17_specialist_integration/data"
    os.makedirs(out_dir, exist_ok=True)
    train.to_csv(f"{out_dir}/train_v4.csv", index=False)
    audit.to_csv(f"{out_dir}/audit_v4.csv", index=False)
    print(f"✅ V4 Feature Store Built with Mini-Series Specialist. (Train: {len(train)}, Audit: {len(audit)})")

if __name__ == "__main__":
    build_feature_store_v4()
