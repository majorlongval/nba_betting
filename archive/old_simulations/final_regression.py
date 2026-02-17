import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import precision_score

def run_regression_v4():
    print("\n--- Starting Final Regression Edge ---")
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE')
    
    # Feature Engineering: Use Differentials ONLY
    base_stats = ['PTS', 'FG_PCT', 'FG3_PCT', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'PLUS_MINUS']
    diff_features = []
    for stat in base_stats:
        for period in ['10']:
            col_diff = f'{stat}_DIFF_ROLL{period}'
            df[col_diff] = df[f'{stat}_ROLL{period}_HOME'] - df[f'{stat}_ROLL{period}_AWAY']
            diff_features.append(col_diff)

    df = df.dropna(subset=diff_features + ['PLUS_MINUS_HOME', 'line']).copy()
    X = df[diff_features]
    y_margin = df['PLUS_MINUS_HOME']
    
    train_idx = int(len(df) * 0.7)
    X_train, y_train = X.iloc[:train_idx], y_margin.iloc[:train_idx]
    X_val, y_val_margin = X.iloc[train_idx:], y_margin.iloc[train_idx:]
    val_spreads = df['line'].iloc[train_idx:].values
    
    # 1. Train Regression
    reg = xgb.XGBRegressor(n_estimators=1000, max_depth=3, learning_rate=0.01)
    reg.fit(X_train, y_train)
    
    # 2. Predicted Margin
    pred_margin = reg.predict(X_val)
    
    # 3. Discrepancy
    discrepancy = pred_margin + val_spreads # Positive if model expects cover
    
    actual_cover = (y_val_margin + val_spreads > 0).astype(int)
    predicted_cover = (discrepancy > 0).astype(int)
    
    print("\nFINAL EDGE RESULTS:")
    for d_thresh in [0, 2, 4, 6, 8]:
        mask = np.abs(discrepancy) > d_thresh
        if mask.sum() > 0:
            p = precision_score(actual_cover[mask], predicted_cover[mask])
            print(f"Edge > {d_thresh} pts: Prec={p:.4f}, Bets={mask.sum()}/{len(X_val)}")

if __name__ == "__main__":
    run_regression_v4()
