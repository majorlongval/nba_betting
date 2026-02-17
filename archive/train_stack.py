import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, accuracy_score
from sklearn.model_selection import StratifiedKFold

def run_stacked_model():
    print("\n--- Starting Loop 3.4: Stacking Ensemble (The Judge) ---")
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE')
    
    # Selected Features from RFECV
    selected_features = [
        'FG_PCT_ROLL10_HOME', 'FG3_PCT_ROLL5_HOME', 'FT_PCT_ROLL10_HOME', 'OREB_ROLL10_HOME', 
        'AST_ROLL5_HOME', 'STL_ROLL5_HOME', 'TOV_ROLL5_HOME', 'TOV_ROLL10_HOME', 
        'FG_PCT_ROLL5_AWAY', 'FG3_PCT_ROLL5_AWAY', 'FG3_PCT_ROLL10_AWAY', 'FT_PCT_ROLL10_AWAY', 
        'FG_PCT_DIFF_ROLL10', 'FT_PCT_DIFF_ROLL5', 'FT_PCT_DIFF_ROLL10', 'DREB_DIFF_ROLL5', 
        'REB_DIFF_ROLL10', 'STL_DIFF_ROLL5', 'BLK_DIFF_ROLL5', 'TOV_DIFF_ROLL10'
    ]
    
    # Calculate Differentials
    base_stats = ['PTS', 'FG_PCT', 'FG3_PCT', 'FT_PCT', 'OREB', 'DREB', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'PLUS_MINUS']
    for stat in base_stats:
        for period in ['5', '10']:
            col_name = f'{stat}_DIFF_ROLL{period}'
            if col_name not in df.columns:
                df[col_name] = df[f'{stat}_ROLL{period}_HOME'] - df[f'{stat}_ROLL{period}_AWAY']

    df = df.dropna(subset=selected_features + ['TARGET', 'line'])
    X = df[selected_features]
    y = df['TARGET']
    spreads = df['line']
    
    # Split into Train (70%), Stacking (15%), Val (15%)
    # We need a separate set to train the Level 1 model to avoid leakage
    train_idx = int(len(df) * 0.7)
    stack_idx = int(len(df) * 0.85)
    
    X_train, y_train = X.iloc[:train_idx], y.iloc[:train_idx]
    X_stack, y_stack = X.iloc[train_idx:stack_idx], y.iloc[train_idx:stack_idx]
    X_val, y_val = X.iloc[stack_idx:], y.iloc[stack_idx:]
    
    spread_stack = spreads.iloc[train_idx:stack_idx]
    spread_val = spreads.iloc[stack_idx:]
    
    # --- LEVEL 0: Base Models ---
    print("Training Level 0 Models (XGB, LGBM, LogReg)...")
    m1 = xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=100, eval_metric='logloss')
    m2 = lgb.LGBMClassifier(num_leaves=31, learning_rate=0.05, n_estimators=100, verbose=-1)
    m3 = LogisticRegression(max_iter=1000)
    
    m1.fit(X_train, y_train)
    m2.fit(X_train, y_train)
    m3.fit(X_train, y_train)
    
    # Generate Probabilities for Level 1
    p1_stack = m1.predict_proba(X_stack)[:, 1]
    p2_stack = m2.predict_proba(X_stack)[:, 1]
    p3_stack = m3.predict_proba(X_stack)[:, 1]
    
    # Level 1 Input: [Probabilities from Base Models] + [The Spread Line]
    X_meta_stack = pd.DataFrame({
        'xgb_p': p1_stack,
        'lgbm_p': p2_stack,
        'log_p': p3_stack,
        'market_spread': spread_stack.values
    })
    
    # --- LEVEL 1: The Judge ---
    print("Training Level 1 Meta-Model (The Judge)...")
    judge = LogisticRegression()
    judge.fit(X_meta_stack, y_stack)
    
    # --- VALIDATION ---
    p1_val = m1.predict_proba(X_val)[:, 1]
    p2_val = m2.predict_proba(X_val)[:, 1]
    p3_val = m3.predict_proba(X_val)[:, 1]
    
    X_meta_val = pd.DataFrame({
        'xgb_p': p1_val,
        'lgbm_p': p2_val,
        'log_p': p3_val,
        'market_spread': spread_val.values
    })
    
    y_final_pred = judge.predict(X_meta_val)
    final_prec = precision_score(y_val, y_final_pred)
    final_acc = accuracy_score(y_val, y_final_pred)
    
    print(f"\nFinal Stack Results:")
    print(f"Validation Precision: {final_prec:.4f}")
    print(f"Validation Accuracy: {final_acc:.4f}")
    
    # Log and Save
    with open("projects/nba_betting/models/stack_v1.pkl", 'wb') as f:
        pickle.dump({'base_models': [m1, m2, m3], 'judge': judge}, f)
        
    with open("projects/nba_betting/EXPERIMENT_LOG.md", "a") as log:
        log.write(f"\n### Loop 3.4: The Stack (XGB + LGBM + LogReg + Market Spread)\n")
        log.write(f"- **Precision:** {final_prec:.4f}\n")
        log.write(f"- **Accuracy:** {final_acc:.4f}\n")
        log.write(f"- **Mechanism:** Level 1 Judge uses probabilities + raw market spread.\n")

if __name__ == "__main__":
    run_stacked_model()
