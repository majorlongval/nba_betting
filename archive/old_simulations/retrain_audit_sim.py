import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
from sklearn.metrics import accuracy_score

def train_and_audit_2022_2023():
    print("--- 🏛️ WAR ROOM: 2022 TRAINING -> 2023 REAL-PRICE AUDIT ---")
    
    # 1. Load Data
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    
    # 2. Load Kaggle Odds
    kaggle = pd.read_csv("projects/nba_betting/data/oddsData.csv")
    kaggle['date'] = pd.to_datetime(kaggle['date'])
    kaggle_home = kaggle[kaggle['home/visitor'] == 'vs'].copy()
    
    team_map = {
        'Atlanta': 'ATL', 'Boston': 'BOS', 'Brooklyn': 'BKN', 'Charlotte': 'CHA',
        'Chicago': 'CHI', 'Cleveland': 'CLE', 'Dallas': 'DAL', 'Denver': 'DEN',
        'Detroit': 'DET', 'Golden State': 'GSW', 'Houston': 'HOU', 'Indiana': 'IND',
        'LA Clippers': 'LAC', 'LA Lakers': 'LAL', 'Memphis': 'MEM', 'Miami': 'MIA',
        'Milwaukee': 'MIL', 'Minnesota': 'MIN', 'New Orleans': 'NOP', 'New York': 'NYK',
        'Oklahoma City': 'OKC', 'Orlando': 'ORL', 'Philadelphia': 'PHI', 'Phoenix': 'PHX',
        'Portland': 'POR', 'Sacramento': 'SAC', 'San Antonio': 'SAS', 'Toronto': 'TOR',
        'Utah': 'UTA', 'Washington': 'WAS'
    }
    kaggle_home['team_abbrev'] = kaggle_home['team'].map(team_map)
    
    # 3. Merge Datasets
    merged = df.merge(kaggle_home[['date', 'team_abbrev', 'moneyLine']], 
                     left_on=['GAME_DATE', 'TEAM_ABBREVIATION_HOME'], 
                     right_on=['date', 'team_abbrev'], how='inner')
    
    # Feature Engineering
    base_stats = ['PTS', 'FG_PCT', 'FG3_PCT', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'PLUS_MINUS']
    features = []
    for s in base_stats:
        col = f'{s}_DIFF_ROLL10'
        merged[col] = merged[f'{s}_ROLL10_HOME'] - merged[f'{s}_ROLL10_AWAY']
        features.append(col)
    
    merged['TARGET_WIN'] = (merged['PLUS_MINUS_HOME'] > 0).astype(int)
    merged = merged.dropna(subset=features + ['TARGET_WIN'])
    
    # 4. CHRONOLOGICAL SPLIT (Train up to end of 2021-22 Season)
    # The 2022-23 season typically starts Oct 2022.
    train_df = merged[merged['GAME_DATE'] < '2022-10-01'].copy()
    audit_df = merged[merged['GAME_DATE'] >= '2022-10-01'].copy()
    
    print(f"Training Games (Pre-2022): {len(train_df)}")
    print(f"Audit Games (2022-23 Season): {len(audit_df)}")
    
    # 5. Train Model
    model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
    model.fit(train_df[features], train_df['TARGET_WIN'])
    
    # 6. Audit Simulation (1/4 Kelly)
    audit_df['win_prob'] = model.predict_proba(audit_df[features])[:, 1]
    
    def convert_ml_to_decimal(ml):
        if ml > 0: return (ml / 100) + 1
        return (100 / abs(ml)) + 1

    bankroll = 100.0
    initial_bankroll = 100.0
    fractional_kelly = 0.25
    history = []
    
    for _, game in audit_df.iterrows():
        p = game['win_prob']
        odds = convert_ml_to_decimal(game['moneyLine'])
        b = odds - 1
        q = 1 - p
        f_star = (b * p - q) / b
        
        if f_star > 0:
            # 1/4 Kelly with 2% safety cap
            stake_pct = min(f_star * fractional_kelly, 0.02)
            stake = bankroll * stake_pct
            if game['TARGET_WIN'] == 1:
                bankroll += stake * (odds - 1)
            else:
                bankroll -= stake
        history.append(bankroll)

    print(f"\n--- AUDIT RESULTS (REAL 2022-23 PRICES) ---")
    print(f"Final Bankroll: ${bankroll:.2f}")
    print(f"Total ROI: {((bankroll - initial_bankroll) / initial_bankroll) * 100:.1f}%")
    print(f"Max Drawdown: ${min(history):.2f}")
    
    # Check Accuracy
    acc = accuracy_score(audit_df['TARGET_WIN'], (audit_df['win_prob'] > 0.5).astype(int))
    print(f"Model Accuracy on Audit: {acc:.1%}")

if __name__ == "__main__":
    train_and_audit_2022_2023()
