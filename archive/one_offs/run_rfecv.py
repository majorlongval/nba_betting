import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold

def run_rfecv_selection():
    print("\n--- Starting Loop 3.2: RFECV Feature Selection ---")
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE')
    
    # Identify feature columns (everything ending in _ROLL5 or _ROLL10)
    features = [c for col in ['_HOME', '_AWAY'] for c in df.columns if c.endswith(('_ROLL5' + col, '_ROLL10' + col))]
    
    # Create Differentials (Home - Away)
    diff_features = []
    base_stats = ['PTS', 'FG_PCT', 'FG3_PCT', 'FT_PCT', 'OREB', 'DREB', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'PLUS_MINUS']
    for stat in base_stats:
        for period in ['5', '10']:
            col_name = f'{stat}_DIFF_ROLL{period}'
            df[col_name] = df[f'{stat}_ROLL{period}_HOME'] - df[f'{stat}_ROLL{period}_AWAY']
            diff_features.append(col_name)
            
    all_candidate_features = features + diff_features
    df = df.dropna(subset=all_candidate_features + ['TARGET'])
    
    X = df[all_candidate_features]
    y = df['TARGET']
    
    # Stratified K-Fold for RFECV
    cv = StratifiedKFold(3)
    
    print(f"Running RFECV on {len(all_candidate_features)} candidate features...")
    clf = xgb.XGBClassifier(max_depth=3, learning_rate=0.1, n_estimators=50, eval_metric='logloss')
    
    selector = RFECV(estimator=clf, step=1, cv=cv, scoring='precision', verbose=1)
    selector.fit(X, y)
    
    selected_features = X.columns[selector.support_].tolist()
    
    print(f"\nRFECV complete!")
    print(f"Selected {len(selected_features)} features:")
    for f in selected_features:
        print(f" - {f}")
        
    # Log results
    with open("projects/nba_betting/EXPERIMENT_LOG.md", "a") as log:
        log.write(f"\n### Loop 3.2: RFECV Automated Feature Selection\n")
        log.write(f"- **Total Candidates:** {len(all_candidate_features)}\n")
        log.write(f"- **Total Selected:** {len(selected_features)}\n")
        log.write(f"- **Selected Features:** {selected_features}\n")

if __name__ == "__main__":
    run_rfecv_selection()
