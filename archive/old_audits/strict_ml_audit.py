import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import accuracy_score

def strict_moneyline_audit():
    print("--- 🛡️ STRICT MONEYLINE HOLDOUT AUDIT ---")
    
    # 1. Load ML Model
    with open('projects/nba_betting/models/moneyline_win_prob_v1.pkl', 'rb') as f:
        model = pickle.load(f)
    
    # 2. Load Data
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['TARGET_WIN'] = (df['PLUS_MINUS_HOME'] > 0).astype(int)
    
    features = []
    base_stats = ['PTS', 'FG_PCT', 'FG3_PCT', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'PLUS_MINUS']
    for stat in base_stats:
        col_diff = f'{stat}_DIFF_ROLL10'
        df[col_diff] = df[f'{stat}_ROLL10_HOME'] - df[f'{stat}_ROLL10_AWAY']
        features.append(col_diff)
    
    df = df.dropna(subset=features + ['TARGET_WIN']).sort_values('GAME_DATE')
    
    # 3. CHRONOLOGICAL HOLDOUT (Last 20% ONLY)
    split_idx = int(len(df) * 0.8)
    holdout_df = df.iloc[split_idx:].copy()
    
    print(f"Auditing on UNTOUCHED holdout: {holdout_df['GAME_DATE'].min()} to {holdout_df['GAME_DATE'].max()}")
    print(f"Total Holdout Games: {len(holdout_df)}")
    
    # 4. Predictions
    holdout_df['win_prob'] = model.predict_proba(holdout_df[features])[:, 1]
    
    # 5. Accuracy at Thresholds
    print(f"\n{'THRESHOLD':<10} | {'VOLUME':<10} | {'ACCURACY':<10}")
    print("-" * 35)
    
    for t in [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]:
        matches = holdout_df[holdout_df['win_prob'] > t]
        if len(matches) == 0: continue
        acc = accuracy_score(matches['TARGET_WIN'], (matches['win_prob'] > 0.5).astype(int))
        print(f"{t:>9.2f}  | {len(matches):>10} | {acc:>9.2%}")

if __name__ == "__main__":
    strict_moneyline_audit()
