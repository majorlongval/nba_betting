import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import precision_score, accuracy_score

def run_pure_stats_market_cover_loop():
    print(f"\n--- Starting Loop 2.4: Pure Stats vs. Actual Market Result (No Spread Input) ---")
    df = pd.read_csv("projects/nba_betting/data/merged_stats_odds.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE')
    
    # Feature Engineering
    df['PLUS_MINUS_ROLLING'] = df.groupby('TEAM_ID')['PLUS_MINUS'].transform(lambda x: x.shift(1).rolling(5).mean())
    df['REB_ROLLING'] = df.groupby('TEAM_ID')['REB'].transform(lambda x: x.shift(1).rolling(5).mean())
    df['POSS'] = df['FGA'] + (0.44 * df['FTA']) - df['OREB'] + df['TOV']
    df['OFF_EFF_RAW'] = 100 * (df['PTS'] / df['POSS'])
    df['OFF_EFF'] = df.groupby('TEAM_ID')['OFF_EFF_RAW'].transform(lambda x: x.shift(1).rolling(5).mean())
    
    # TARGET: Did they cover the ACTUAL spread?
    df['TARGET'] = (df['PLUS_MINUS'] + df['SPREAD_LINE'] > 0).astype(int)
    
    # Input Features: Stats ONLY (No Spread Line)
    feature_cols = ['PLUS_MINUS_ROLLING', 'OFF_EFF', 'REB_ROLLING']
    
    df = df.dropna(subset=feature_cols + ['TARGET'])
    
    X = df[feature_cols]
    y = df['TARGET']
    
    split_idx = int(len(df) * 0.7)
    val_idx = int(len(df) * 0.85)
    X_train, y_train = X.iloc[:split_idx], y.iloc[:split_idx]
    X_val, y_val = X.iloc[val_idx:], y.iloc[val_idx:]
    
    weights = np.linspace(0.5, 1.0, len(y_train))
    
    clf = xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=100, eval_metric='logloss')
    clf.fit(X_train, y_train, sample_weight=weights)
    
    y_pred = clf.predict(X_val)
    prec = precision_score(y_val, y_pred)
    acc = accuracy_score(y_val, y_pred)
    
    print(f"Results (Pure Stats predicting Market Cover):")
    print(f"Precision: {prec:.4f}")
    print(f"Accuracy: {acc:.4f}")
    
    # Log
    with open("projects/nba_betting/EXPERIMENT_LOG.md", "a") as log:
        log.write(f"\n### Loop 2.4: Pure Stats vs Market Target (No Spread Input)\n- **Precision:** {prec:.4f}\n- **Accuracy:** {acc:.4f}\n")
        
    return prec

if __name__ == "__main__":
    run_pure_stats_market_cover_loop()
