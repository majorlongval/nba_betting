import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import precision_score

def run_regression_v11():
    print("\n--- Final Series: The Underdog Differential ---")
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE')
    
    # Feature Engineering: Stat Differential vs. Line
    df['PLUS_DIFF'] = df['PLUS_MINUS_ROLL10_HOME'] - df['PLUS_MINUS_ROLL10_AWAY']
    
    # Target: Cover
    df['COVERED'] = (df['PLUS_MINUS_HOME'] + df['line'] > 0).astype(int)
    
    # FILTER FOR BIG DISCREPANCIES ONLY
    df['STAT_EDGE'] = df['PLUS_DIFF'] + df['line']
    
    # Train ONLY on games where stats and market disagreed by more than 5 pts
    df_train_filtered = df[(df.index < int(len(df)*0.7)) & (np.abs(df['STAT_EDGE']) > 5)]
    df_val = df[df.index >= int(len(df)*0.7)]
    
    X_train = df_train_filtered[['PLUS_DIFF', 'line']]
    y_train = df_train_filtered['COVERED']
    
    model = xgb.XGBClassifier(n_estimators=100, max_depth=3).fit(X_train, y_train)
    
    print("\nEvaluating Filtered Training Edge:")
    for thresh in [0.5, 0.52, 0.55]:
        probs = model.predict_proba(df_val[['PLUS_DIFF', 'line']])[:, 1]
        mask = (probs > thresh) | (probs < (1 - thresh))
        if mask.sum() > 0:
            preds = (probs[mask] > 0.5).astype(int)
            prec = precision_score(df_val['COVERED'][mask], preds)
            print(f"Confidence {thresh*100:.0f}%: Prec={prec:.4f}, Bets={mask.sum()}/{len(df_val)}")

if __name__ == "__main__":
    run_regression_v11()
