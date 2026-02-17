import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import precision_score, accuracy_score

def run_regression_v2():
    print("\n--- Starting Series 4: True Regression Edge (V2) ---")
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE')
    
    selected_features = [
        'FG_PCT_ROLL10_HOME', 'FG3_PCT_ROLL5_HOME', 'FT_PCT_ROLL10_HOME', 'OREB_ROLL10_HOME', 
        'AST_ROLL5_HOME', 'STL_ROLL5_HOME', 'TOV_ROLL5_HOME', 'TOV_ROLL10_HOME', 
        'FG_PCT_ROLL5_AWAY', 'FG3_PCT_ROLL5_AWAY', 'FG3_PCT_ROLL10_AWAY', 'FT_PCT_ROLL10_AWAY'
    ]
    
    df = df.dropna(subset=selected_features + ['PLUS_MINUS_HOME', 'line']).copy()
    X = df[selected_features]
    y_margin = df['PLUS_MINUS_HOME']
    spreads = df['line']
    
    train_idx = int(len(df) * 0.7)
    val_idx = int(len(df) * 0.85)
    
    X_train, y_train = X.iloc[:train_idx], y_margin.iloc[:train_idx]
    X_val, y_val_actual = X.iloc[val_idx:], y_margin.iloc[val_idx:]
    val_spreads = spreads.iloc[val_idx:]
    
    print(f"Training on {len(X_train)} games...")
    model = xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.03)
    model.fit(X_train, y_train)
    
    pred_margin = model.predict(X_val)
    
    # Market Expected Margin is -Line (e.g. Line is -5, Market expects Win by 5)
    market_expected = -val_spreads.values
    edge = pred_margin - market_expected
    
    # Predict Cover based on predicted margin
    # If pred_margin + spread > 0, we predict a cover.
    predicted_cover = (pred_margin + val_spreads.values > 0).astype(int)
    actual_cover = (y_val_actual.values + val_spreads.values > 0).astype(int)
    
    # Testing different confidence thresholds
    for threshold in [1.0, 3.0, 5.0, 7.0]:
        bets_mask = np.abs(edge) > threshold
        if bets_mask.sum() > 0:
            p = precision_score(actual_cover[bets_mask], predicted_cover[bets_mask])
            a = accuracy_score(actual_cover[bets_mask], predicted_cover[bets_mask])
            print(f"Threshold > {threshold}: Prec={p:.4f}, Bets={bets_mask.sum()}")
        else:
            print(f"Threshold > {threshold}: No bets.")

if __name__ == "__main__":
    run_regression_v2()
