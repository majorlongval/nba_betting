import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import precision_score

def run_regression_v5():
    print("\n--- Starting Series 11: Relative Edge Engine ---")
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE')
    
    # NEW FEATURE: DISCREPANCY SCORE
    # We predict the margin, subtract the spread, and see if THAT explains the cover.
    
    base_stats = ['PTS', 'FG_PCT', 'REB', 'PLUS_MINUS']
    diff_features = []
    for stat in base_stats:
        col_diff = f'{stat}_DIFF_ROLL10'
        df[col_diff] = df[f'{stat}_ROLL10_HOME'] - df[f'{stat}_ROLL10_AWAY']
        diff_features.append(col_diff)

    df = df.dropna(subset=diff_features + ['PLUS_MINUS_HOME', 'line']).copy()
    
    # 1. TRAIN MARGIN PREDICTOR
    train_idx = int(len(df) * 0.7)
    X_train, y_train_m = df[diff_features].iloc[:train_idx], df['PLUS_MINUS_HOME'].iloc[:train_idx]
    reg = xgb.XGBRegressor().fit(X_train, y_train_m)
    
    # 2. CALC DISCREPANCY FOR ENTIRE DATASET
    df['PRED_MARGIN'] = reg.predict(df[diff_features])
    df['DISCREPANCY'] = df['PRED_MARGIN'] + df['line']
    
    # 3. TRAIN COVER PREDICTOR ON DISCREPANCY + RAW STATS
    X_cover = df[['DISCREPANCY'] + diff_features]
    y_cover = (df['PLUS_MINUS_HOME'] + df['line'] > 0).astype(int)
    
    X_train_c, y_train_c = X_cover.iloc[:train_idx], y_cover.iloc[:train_idx]
    X_val_c, y_val_c = X_cover.iloc[train_idx:], y_cover.iloc[train_idx:]
    
    clf = xgb.XGBClassifier(n_estimators=200, max_depth=3).fit(X_train_c, y_train_c)
    probs = clf.predict_proba(X_val_c)[:, 1]
    
    print("\nEvaluating Hybrid Discrepancy:")
    for thresh in [0.5, 0.52, 0.55]:
        mask = (probs > thresh) | (probs < (1 - thresh))
        if mask.sum() > 0:
            preds = (probs[mask] > 0.5).astype(int)
            prec = precision_score(y_val_c[mask], preds)
            print(f"Confidence {thresh*100:.0f}%: Prec={prec:.4f}, Bets={mask.sum()}/{len(y_val_c)}")

if __name__ == "__main__":
    run_regression_v5()
