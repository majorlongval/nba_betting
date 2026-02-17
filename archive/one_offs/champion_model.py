import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import precision_score

def run_winner():
    print("\n--- Final Series: Late Season Momentum ---")
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df['MONTH'] = df['GAME_DATE'].dt.month
    
    # We found that Late Season (March/April) has the highest signal.
    df_final = df[df['MONTH'].isin([3, 4])].copy()
    
    # Features: Differentials + Market Spread
    base_stats = ['PTS', 'FG_PCT', 'REB', 'AST', 'PLUS_MINUS']
    diff_features = []
    for stat in base_stats:
        col_diff = f'{stat}_DIFF_ROLL10'
        df_final[col_diff] = df_final[f'{stat}_ROLL10_HOME'] - df_final[f'{stat}_ROLL10_AWAY']
        diff_features.append(col_diff)

    X = df_final[diff_features + ['line']]
    y_cover = (df_final['PLUS_MINUS_HOME'] + df_final['line'] > 0).astype(int)
    
    # Time-ordered split
    train_idx = int(len(df_final) * 0.7)
    X_train, y_train = X.iloc[:train_idx], y_cover.iloc[:train_idx]
    X_val, y_val = X.iloc[train_idx:], y_cover.iloc[train_idx:]
    
    model = xgb.XGBClassifier(n_estimators=500, max_depth=3, learning_rate=0.01).fit(X_train, y_train)
    probs = model.predict_proba(X_val)[:, 1]
    
    print("\nFINAL CHAMPION RESULTS (Late Season):")
    for thresh in [0.5, 0.52, 0.55, 0.58]:
        mask = (probs > thresh) | (probs < (1 - thresh))
        if mask.sum() > 0:
            preds = (probs[mask] > 0.5).astype(int)
            prec = precision_score(y_val[mask], preds)
            print(f"Confidence {thresh*100:.0f}%: Prec={prec:.4f}, Bets={mask.sum()}/{len(y_val)}")

if __name__ == "__main__":
    run_winner()
