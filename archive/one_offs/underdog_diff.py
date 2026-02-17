import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import precision_score

def run_regression_v8():
    print("\n--- Final Series: The Underdog Differential ---")
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE')
    
    # We want to know when the "Market Favorite" is actually worse in stats.
    # Feature: Stat Differential vs. Line
    df['REB_DIFF'] = df['REB_ROLL10_HOME'] - df['REB_ROLL10_AWAY']
    df['FG_DIFF'] = df['FG_PCT_ROLL10_HOME'] - df['FG_PCT_ROLL10_AWAY']
    
    # Home Favorite but Away has better stats?
    df['FAVORITE_MISMATCH'] = ((df['line'] < 0) & (df['FG_DIFF'] < 0)).astype(int)
    
    # Target: Cover
    df['COVERED'] = (df['PLUS_MINUS_HOME'] + df['line'] > 0).astype(int)
    
    feature_cols = ['REB_DIFF', 'FG_DIFF', 'line', 'FAVORITE_MISMATCH']
    df = df.dropna(subset=feature_cols + ['COVERED']).copy()
    
    X = df[feature_cols]
    y = df['COVERED']
    
    train_idx = int(len(df) * 0.7)
    X_train, y_train = X.iloc[:train_idx], y.iloc[:train_idx]
    X_val, y_val = X.iloc[train_idx:], y.iloc[train_idx:]
    
    model = xgb.XGBClassifier(n_estimators=100, max_depth=3).fit(X_train, y_train)
    probs = model.predict_proba(X_val)[:, 1]
    
    print("\nFinal Result Analysis:")
    for thresh in [0.5, 0.52, 0.55]:
        mask = (probs > thresh) | (probs < (1 - thresh))
        if mask.sum() > 0:
            preds = (probs[mask] > 0.5).astype(int)
            prec = precision_score(y_val[mask], preds)
            print(f"Confidence {thresh*100:.0f}%: Prec={prec:.4f}, Bets={mask.sum()}/{len(y_val)}")

if __name__ == "__main__":
    run_regression_v8()
