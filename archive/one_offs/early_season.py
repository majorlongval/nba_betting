import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import precision_score

def run_early_season_loop():
    print("\n--- Starting Series 9: Early Season Volatility (Oct/Nov) ---")
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df['MONTH'] = df['GAME_DATE'].dt.month
    
    # Filter for Early Season (October & November)
    # This is when markets are still calibrating to new rosters.
    df_early = df[df['MONTH'].isin([10, 11])].copy()
    
    base_stats = ['PTS', 'FG_PCT', 'REB', 'AST', 'PLUS_MINUS']
    diff_features = []
    for stat in base_stats:
        for period in ['5']: # Use shorter rolling window for early season
            col_diff = f'{stat}_DIFF_ROLL{period}'
            df_early[col_diff] = df_early[f'{stat}_ROLL{period}_HOME'] - df_early[f'{stat}_ROLL{period}_AWAY']
            diff_features.append(col_diff)

    df_early = df_early.dropna(subset=diff_features + ['PLUS_MINUS_HOME', 'line']).copy()
    X = df_early[diff_features]
    y_cover = (df_early['PLUS_MINUS_HOME'] + df_early['line'] > 0).astype(int)
    
    train_idx = int(len(df_early) * 0.7)
    X_train, y_train = X.iloc[:train_idx], y_cover.iloc[:train_idx]
    X_val, y_val = X.iloc[train_idx:], y_cover.iloc[train_idx:]
    
    model = xgb.XGBClassifier(n_estimators=100, max_depth=3).fit(X_train, y_train)
    probs = model.predict_proba(X_val)[:, 1]
    
    print("\nEvaluating Early Season Edge:")
    for thresh in [0.5, 0.52, 0.55]:
        mask = (probs > thresh) | (probs < (1 - thresh))
        if mask.sum() > 0:
            preds = (probs[mask] > 0.5).astype(int)
            prec = precision_score(y_val[mask], preds)
            print(f"Confidence {thresh*100:.0f}%: Prec={prec:.4f}, Bets={mask.sum()}/{len(y_val)}")

if __name__ == "__main__":
    run_early_season_loop()
