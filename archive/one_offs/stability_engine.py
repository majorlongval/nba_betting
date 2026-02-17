import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import precision_score

def run_regression_v6():
    print("\n--- Starting Series 12: Weighted Stability Engine ---")
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE')
    
    # Feature Engineering: Use Differentials ONLY
    base_stats = ['PTS', 'FG_PCT', 'FG3_PCT', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'PLUS_MINUS']
    diff_features = []
    for stat in base_stats:
        # Weighted stability (0.7 * 5-game + 0.3 * 10-game)
        col_w = f'{stat}_WEIGHTED_DIFF'
        df[col_w] = (0.7 * (df[f'{stat}_ROLL5_HOME'] - df[f'{stat}_ROLL5_AWAY'])) + \
                    (0.3 * (df[f'{stat}_ROLL10_HOME'] - df[f'{stat}_ROLL10_AWAY']))
        diff_features.append(col_w)

    df = df.dropna(subset=diff_features + ['PLUS_MINUS_HOME', 'line']).copy()
    X = df[diff_features]
    y_cover = (df['PLUS_MINUS_HOME'] + df['line'] > 0).astype(int)
    
    train_idx = int(len(df) * 0.7)
    X_train, y_train = X.iloc[:train_idx], y_cover.iloc[:train_idx]
    X_val, y_val = X.iloc[train_idx:], y_cover.iloc[train_idx:]
    
    # 1. Train Regression
    model = xgb.XGBClassifier(n_estimators=500, max_depth=3, learning_rate=0.01)
    model.fit(X_train, y_train)
    
    probs = model.predict_proba(X_val)[:, 1]
    
    print("\nFINAL STABILITY RESULTS:")
    for thresh in [0.5, 0.52, 0.55]:
        mask = (probs > thresh) | (probs < (1 - thresh))
        if mask.sum() > 0:
            preds = (probs[mask] > 0.5).astype(int)
            prec = precision_score(y_val[mask], preds)
            print(f"Confidence {thresh*100:.0f}%: Prec={prec:.4f}, Bets={mask.sum()}/{len(y_val)}")

if __name__ == "__main__":
    run_regression_v6()
