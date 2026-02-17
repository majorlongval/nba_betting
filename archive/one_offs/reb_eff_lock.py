import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import precision_score

def run_regression_v7():
    print("\n--- Starting Series 13: The Rebound & Efficiency Lock ---")
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE')
    
    # Feature Engineering: The "Big Three" Stats
    df['REB_DIFF'] = df['REB_ROLL10_HOME'] - df['REB_ROLL10_AWAY']
    df['FG_DIFF'] = df['FG_PCT_ROLL10_HOME'] - df['FG_PCT_ROLL10_AWAY']
    df['PLUS_DIFF'] = df['PLUS_MINUS_ROLL10_HOME'] - df['PLUS_MINUS_ROLL10_AWAY']
    
    # Target: Actual Cover
    df['COVERED'] = (df['PLUS_MINUS_HOME'] + df['line'] > 0).astype(int)
    
    feature_cols = ['REB_DIFF', 'FG_DIFF', 'PLUS_DIFF', 'line']
    df = df.dropna(subset=feature_cols + ['COVERED']).copy()
    
    X = df[feature_cols]
    y = df['COVERED']
    
    train_idx = int(len(df) * 0.7)
    X_train, y_train = X.iloc[:train_idx], y.iloc[:train_idx]
    X_val, y_val = X.iloc[train_idx:], y.iloc[train_idx:]
    
    # Train
    model = xgb.XGBClassifier(n_estimators=100, max_depth=3).fit(X_train, y_train)
    probs = model.predict_proba(X_val)[:, 1]
    
    print("\nEvaluating High Confidence Strategy:")
    for thresh in [0.5, 0.52, 0.55]:
        mask = (probs > thresh) | (probs < (1 - thresh))
        if mask.sum() > 0:
            preds = (probs[mask] > 0.5).astype(int)
            prec = precision_score(y_val[mask], preds)
            print(f"Confidence {thresh*100:.0f}%: Prec={prec:.4f}, Bets={mask.sum()}/{len(y_val)}")

if __name__ == "__main__":
    run_regression_v7()
