import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import precision_score

def run_big_underdog_bias():
    print("\n--- Starting Series 10: Big Underdog Correction ---")
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE')
    
    # Filter for games where Home Team is a BIG underdog (Spread > 7)
    # Market often overestimates blowouts.
    df_dog = df[df['line'] > 7].copy()
    
    base_stats = ['PTS', 'FG_PCT', 'REB', 'PLUS_MINUS']
    diff_features = []
    for stat in base_stats:
        for period in ['10']:
            col_diff = f'{stat}_DIFF_ROLL{period}'
            df_dog[col_diff] = df_dog[f'{stat}_ROLL{period}_HOME'] - df_dog[f'{stat}_ROLL{period}_AWAY']
            diff_features.append(col_diff)

    df_dog = df_dog.dropna(subset=diff_features + ['PLUS_MINUS_HOME', 'line']).copy()
    X = df_dog[diff_features]
    y_cover = (df_dog['PLUS_MINUS_HOME'] + df_dog['line'] > 0).astype(int)
    
    train_idx = int(len(df_dog) * 0.7)
    X_train, y_train = X.iloc[:train_idx], y_cover.iloc[:train_idx]
    X_val, y_val = X.iloc[train_idx:], y_cover.iloc[train_idx:]
    
    model = xgb.XGBClassifier(n_estimators=100, max_depth=3).fit(X_train, y_train)
    probs = model.predict_proba(X_val)[:, 1]
    
    print("\nEvaluating Underdog Edge:")
    for thresh in [0.5, 0.52, 0.55]:
        mask = (probs > thresh) | (probs < (1 - thresh))
        if mask.sum() > 0:
            preds = (probs[mask] > 0.5).astype(int)
            prec = precision_score(y_val[mask], preds)
            print(f"Confidence {thresh*100:.0f}%: Prec={prec:.4f}, Bets={mask.sum()}/{len(y_val)}")

if __name__ == "__main__":
    run_big_underdog_bias()
