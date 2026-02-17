import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, accuracy_score

def run_discrepancy_stack():
    print("\n--- Starting Loop 3.5: Signal Booster (Discrepancy Stack) ---")
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE')
    
    # Calculate Differentials
    base_stats = ['PTS', 'FG_PCT', 'FG3_PCT', 'FT_PCT', 'OREB', 'DREB', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'PLUS_MINUS']
    for stat in base_stats:
        for period in ['5', '10']:
            col_name = f'{stat}_DIFF_ROLL{period}'
            df[col_name] = df[f'{stat}_ROLL{period}_HOME'] - df[f'{stat}_ROLL{period}_AWAY']

    # Selected Features from RFECV
    selected_features = [
        'FG_PCT_ROLL10_HOME', 'FG3_PCT_ROLL5_HOME', 'FT_PCT_ROLL10_HOME', 'OREB_ROLL10_HOME', 
        'AST_ROLL5_HOME', 'STL_ROLL5_HOME', 'TOV_ROLL5_HOME', 'TOV_ROLL10_HOME', 
        'FG_PCT_ROLL5_AWAY', 'FG3_PCT_ROLL5_AWAY', 'FG3_PCT_ROLL10_AWAY', 'FT_PCT_ROLL10_AWAY'
    ]
    diff_features = ['FG_PCT_DIFF_ROLL10', 'FT_PCT_DIFF_ROLL5', 'FT_PCT_DIFF_ROLL10', 'DREB_DIFF_ROLL5', 
                     'REB_DIFF_ROLL10', 'STL_DIFF_ROLL5', 'BLK_DIFF_ROLL5', 'TOV_DIFF_ROLL10']
    
    all_features = selected_features + diff_features
    df = df.dropna(subset=all_features + ['PLUS_MINUS_HOME', 'line'])
    
    X = df[all_features]
    y_margin = df['PLUS_MINUS_HOME']
    spreads = df['line']
    
    train_idx = int(len(df) * 0.7)
    stack_idx = int(len(df) * 0.85)
    
    X_train, y_train_margin = X.iloc[:train_idx], y_margin.iloc[:train_idx]
    X_stack, y_stack_margin = X.iloc[train_idx:stack_idx], y_margin.iloc[train_idx:stack_idx]
    X_val, y_val_margin = X.iloc[stack_idx:], y_margin.iloc[stack_idx:]
    
    spread_stack = spreads.iloc[train_idx:stack_idx]
    spread_val = spreads.iloc[stack_idx:]
    
    print("Training Level 0 Regressors...")
    r1 = xgb.XGBRegressor(max_depth=3, learning_rate=0.05, n_estimators=100)
    r2 = lgb.LGBMRegressor(num_leaves=31, learning_rate=0.05, n_estimators=100, verbose=-1)
    
    r1.fit(X_train, y_train_margin)
    r2.fit(X_train, y_train_margin)
    
    # LEVEL 1: Look for discrepancies
    disc1_stack = r1.predict(X_stack) + spread_stack.values
    disc2_stack = r2.predict(X_stack) + spread_stack.values
    
    X_meta_stack = pd.DataFrame({'disc_xgb': disc1_stack, 'disc_lgbm': disc2_stack})
    y_stack_cover = (y_stack_margin + spread_stack.values > 0).astype(int)
    
    print("Training Level 1 Judge...")
    judge = LogisticRegression()
    judge.fit(X_meta_stack, y_stack_cover)
    
    # Validation
    disc1_val = r1.predict(X_val) + spread_val.values
    disc2_val = r2.predict(X_val) + spread_val.values
    X_meta_val = pd.DataFrame({'disc_xgb': disc1_val, 'disc_lgbm': disc2_val})
    y_val_actual_cover = (y_val_margin + spread_val.values > 0).astype(int)
    
    y_final_probs = judge.predict_proba(X_meta_val)[:, 1]
    y_final_pred = (y_final_probs > 0.5).astype(int)
    
    high_conf_mask = (y_final_probs > 0.6) | (y_final_probs < 0.4)
    final_prec = precision_score(y_val_actual_cover, y_final_pred)
    
    print(f"\nDiscrepancy Stack Results:")
    print(f"Overall Precision: {final_prec:.4f}")
    if high_conf_mask.sum() > 0:
        high_conf_prec = precision_score(y_val_actual_cover[high_conf_mask], y_final_pred[high_conf_mask])
        print(f"High Confidence Precision (>60%): {high_conf_prec:.4f}")
        print(f"High Confidence Bets: {high_conf_mask.sum()} / {len(X_val)}")
    
    # Log
    with open("projects/nba_betting/EXPERIMENT_LOG.md", "a") as log:
        log.write(f"\n### Loop 3.5: Signal Booster (Regression Discrepancies)\n")
        log.write(f"- **Overall Precision:** {final_prec:.4f}\n")
        log.write(f"- **High Conf Bets:** {high_conf_mask.sum()}\n")

if __name__ == "__main__":
    run_discrepancy_stack()
