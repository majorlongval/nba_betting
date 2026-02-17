import pandas as pd
import numpy as np
import os
from tqdm import tqdm

class TeamState:
    def __init__(self, team_id, window=10):
        self.team_id = team_id
        self.window = window
        self.last_game_date = None
        self.streak = 0 # Positive = Win Streak, Negative = Loss Streak
        self.history = {
            'PTS': [], 'FGA': [], 'FG_PCT': [], 'FG3_PCT': [],
            'REB': [], 'AST': [], 'TOV': [], 'PLUS_MINUS': [],
            'OFF_EFF': [] # PTS / FGA
        }
    
    def update(self, stats, game_date, won_game):
        # Update Rest
        self.last_game_date = game_date
        
        # Update Streak
        if won_game:
            self.streak = self.streak + 1 if self.streak > 0 else 1
        else:
            self.streak = self.streak - 1 if self.streak < 0 else -1

        for k in self.history.keys():
            val = stats.get(k, 0)
            if k == 'OFF_EFF' and stats.get('FGA', 0) > 0:
                val = stats['PTS'] / stats['FGA']
            
            self.history[k].append(val)
            # Keep only window size
            if len(self.history[k]) > self.window:
                self.history[k].pop(0)
    
    def get_rolling_stats(self, current_date):
        if len(self.history['PTS']) < 1: # No history
            return None
        
        stats = {}
        # 1. Rolling Stats
        for k, v in self.history.items():
            stats[f'R_{k}'] = np.mean(v)
            
        # 2. Context Stats (Rest, Streak)
        if self.last_game_date:
            days_rest = (current_date - self.last_game_date).days
            stats['REST_DAYS'] = min(days_rest, 7) # Cap at 7 to normalize
            stats['IS_B2B'] = 1 if days_rest == 1 else 0
        else:
            stats['REST_DAYS'] = 3 # Default assumption
            stats['IS_B2B'] = 0
            
        stats['STREAK'] = self.streak
        
        return stats

def build_feature_store_v2():
    print("--- 🏗️ PROJECT MANHATTAN: FEATURE STORE BUILDER V2 (CONTEXT AWARE) ---")
    
    # 1. Load Raw Data
    print("Loading raw stats...")
    raw_path = "projects/nba_betting/data/raw_games_2015_2024.csv"
    if not os.path.exists(raw_path):
        print("❌ Error: Raw games file not found.")
        return
    
    raw_df = pd.read_csv(raw_path)
    raw_df['GAME_DATE'] = pd.to_datetime(raw_df['GAME_DATE'])
    
    # 2. Load Odds
    print("Loading odds...")
    odds_path = "projects/nba_betting/data/historical_odds.csv"
    odds_df = pd.read_csv(odds_path)
    odds_df['GAME_DATE'] = pd.to_datetime(odds_df['game_date'])
    
    # 3. Align Data
    print("Aligning stats with odds...")
    raw_df['IS_HOME'] = raw_df['MATCHUP'].apply(lambda x: 1 if 'vs.' in x else 0)
    
    games_list = []
    grouped = raw_df.groupby('GAME_ID')
    
    for g_id, group in tqdm(grouped, desc="Grouping Games"):
        if len(group) != 2: continue # Skip partial data
        
        home_rows = group[group['IS_HOME'] == 1]
        away_rows = group[group['IS_HOME'] == 0]
        
        if home_rows.empty or away_rows.empty:
            continue # Skip malformed games
            
        home = home_rows.iloc[0]
        away = away_rows.iloc[0]
        
        game_doc = {
            'GAME_ID': g_id,
            'GAME_DATE': home['GAME_DATE'],
            'HOME_TEAM_ID': home['TEAM_ID'],
            'HOME_ABBR': home['TEAM_ABBREVIATION'],
            'AWAY_TEAM_ID': away['TEAM_ID'],
            'AWAY_ABBR': away['TEAM_ABBREVIATION'],
            'PTS_home': home['PTS'],
            'PTS_away': away['PTS'],
            'PM_home': home['PLUS_MINUS'],
            # Store stats for state update
            'stats_home': home.to_dict(),
            'stats_away': away.to_dict()
        }
        games_list.append(game_doc)
        
    games_df = pd.DataFrame(games_list)
    games_df = games_df.sort_values('GAME_DATE').reset_index(drop=True)
    
    # Merge Odds
    final_df = games_df.merge(
        odds_df[['GAME_DATE', 'home_team_abbrev', 'line']], 
        left_on=['GAME_DATE', 'HOME_ABBR'],
        right_on=['GAME_DATE', 'home_team_abbrev'],
        how='inner'
    )
    final_df.rename(columns={'line': 'SPREAD_LINE'}, inplace=True)
    
    # --- SYNTHETIC ODDS INJECTION (KNN MODEL) ---
    import joblib
    print("Loading Oddsmaker Bot...")
    oddsmaker = joblib.load("projects/nba_betting/models/oddsmaker_v1.pkl")
    
    # Predict Home Odds
    # KNN model expects column name 'Spread'
    temp_spreads = final_df[['SPREAD_LINE']].rename(columns={'SPREAD_LINE': 'Spread'})
    final_df['SYNTHETIC_ML_HOME'] = oddsmaker.predict(temp_spreads)
    
    # Predict Away Odds (using -Spread)
    temp_spreads_away = temp_spreads * -1
    final_df['SYNTHETIC_ML_AWAY'] = oddsmaker.predict(temp_spreads_away)
    
    print(f"Matched {len(final_df)} games with odds.")
    
    # 4. Chronological Feature Generation
    print("Generating Chronological Features (No Leakage)...")
    
    team_states = {} # team_id -> TeamState
    dataset_rows = []
    
    for idx, row in tqdm(final_df.iterrows(), total=len(final_df), desc="Processing History"):
        h_id = row['HOME_TEAM_ID']
        a_id = row['AWAY_TEAM_ID']
        
        # Init state if new
        if h_id not in team_states: team_states[h_id] = TeamState(h_id)
        if a_id not in team_states: team_states[a_id] = TeamState(a_id)
        
        # 1. GET FEATURES (Before Game)
        h_rolling = team_states[h_id].get_rolling_stats(row['GAME_DATE'])
        a_rolling = team_states[a_id].get_rolling_stats(row['GAME_DATE'])
        
        # Only proceed if both teams have history
        if h_rolling and a_rolling:
            # Construct Feature Vector
            features = {
                'GAME_ID': row['GAME_ID'],
                'GAME_DATE': row['GAME_DATE'],
                'SPREAD_LINE': row['SPREAD_LINE'],
                'SYNTHETIC_ML_HOME': row['SYNTHETIC_ML_HOME'],
                'SYNTHETIC_ML_AWAY': row['SYNTHETIC_ML_AWAY'],
                'TARGET_PTS_HOME': row['PTS_home'],
                'TARGET_PTS_AWAY': row['PTS_away'],
                'TARGET_PM_HOME': row['PM_home'],
                'TARGET_COVER': 1 if (row['PM_home'] + row['SPREAD_LINE'] > 0) else 0
            }
            
            # Add Home Rolling Stats
            for k, v in h_rolling.items(): features[f'HOME_{k}'] = v
            # Add Away Rolling Stats
            for k, v in a_rolling.items(): features[f'AWAY_{k}'] = v
            
            # Add Differentials (Crucial for Neural Nets)
            features['DIFF_PTS'] = h_rolling['R_PTS'] - a_rolling['R_PTS']
            features['DIFF_EFF'] = h_rolling['R_OFF_EFF'] - a_rolling['R_OFF_EFF']
            features['DIFF_PM']  = h_rolling['R_PLUS_MINUS'] - a_rolling['R_PLUS_MINUS']
            features['DIFF_REST'] = h_rolling['REST_DAYS'] - a_rolling['REST_DAYS']
            features['DIFF_STREAK'] = h_rolling['STREAK'] - a_rolling['STREAK']
            
            dataset_rows.append(features)
            
        # 2. UPDATE STATE (After Game)
        # Determine winner for streak update
        h_won = row['PM_home'] > 0
        a_won = row['PM_home'] < 0
        
        team_states[h_id].update(row['stats_home'], row['GAME_DATE'], h_won)
        team_states[a_id].update(row['stats_away'], row['GAME_DATE'], a_won)
        
    # 5. Save Feature Store
    feature_df = pd.DataFrame(dataset_rows)
    
    # Audit Split
    audit_start = pd.to_datetime("2023-10-01")
    train = feature_df[feature_df['GAME_DATE'] < audit_start]
    audit = feature_df[feature_df['GAME_DATE'] >= audit_start]
    
    out_dir = "projects/nba_betting/experiments/unified_brain/data"
    train.to_csv(f"{out_dir}/v16_features_train_v2.csv", index=False)
    audit.to_csv(f"{out_dir}/v16_features_audit_v2.csv", index=False)
    
    print(f"✅ Feature Store V2 Built (Fixed ML Cols).")
    print(f"   Train: {len(train)} | Audit: {len(audit)}")
    print(f"   Saved to {out_dir}")

if __name__ == "__main__":
    build_feature_store_v2()
