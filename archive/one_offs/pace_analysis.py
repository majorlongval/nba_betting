import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import precision_score

def run_regression_v3():
    print("\n--- Starting Series 6: The Over/Under & Pace Analysis ---")
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE')
    
    # Feature Engineering: PACE
    # Possessions = FGA + 0.44 * FTA - ORB + TOV
    df['POSS_HOME'] = df['FGA_HOME'] + 0.44 * df['FTA_HOME'] - df['OREB_HOME'] + df['TOV_HOME']
    df['POSS_AWAY'] = df['FGA_AWAY'] + 0.44 * df['FTA_AWAY'] - df['OREB_AWAY'] + df['TOV_AWAY']
    
    df['PACE_ROLL10_HOME'] = df.groupby('TEAM_ID_HOME')['POSS_HOME'].transform(lambda x: x.shift(1).rolling(10).mean())
    df['PACE_ROLL10_AWAY'] = df.groupby('TEAM_ID_AWAY')['POSS_AWAY'].transform(lambda x: x.shift(1).rolling(10).mean())
    
    # Differential in scoring per possession
    df['OFF_EFF_HOME'] = 100 * (df['PTS_HOME'] / df['POSS_HOME'])
    df['OFF_EFF_ROLL10_HOME'] = df.groupby('TEAM_ID_HOME')['OFF_EFF_HOME'].transform(lambda x: x.shift(1).rolling(10).mean())
    
    df['OFF_EFF_AWAY'] = 100 * (df['PTS_AWAY'] / df['POSS_AWAY'])
    df['OFF_EFF_ROLL10_AWAY'] = df.groupby('TEAM_ID_AWAY')['OFF_EFF_AWAY'].transform(lambda x: x.shift(1).rolling(10).mean())

    df['COVERED'] = (df['PLUS_MINUS_HOME'] + df['line'] > 0).astype(int)
    
    feature_cols = ['PACE_ROLL10_HOME', 'PACE_ROLL10_AWAY', 'OFF_EFF_ROLL10_HOME', 'OFF_EFF_ROLL10_AWAY', 'line']
    df = df.dropna(subset=feature_cols + ['COVERED'])
    
    X = df[feature_cols]
    y = df['COVERED']
    
    train_idx = int(len(df) * 0.7)
    X_train, y_train = X.iloc[:train_idx], y.iloc[:train_idx]
    X_val, y_val = X.iloc[train_idx:], y.iloc[train_idx:]
    
    model = xgb.XGBClassifier(n_estimators=200, max_depth=3).fit(X_train, y_train)
    probs = model.predict_proba(X_val)[:, 1]
    
    print("\nEvaluating Pace Edge:")
    for thresh in [0.5, 0.52, 0.55]:
        mask = (probs > thresh) | (probs < (1 - thresh))
        if mask.sum() > 0:
            preds = (probs[mask] > 0.5).astype(int)
            prec = precision_score(y_val[mask], preds)
            print(f"Confidence {thresh*100:.0f}%: Prec={prec:.4f}, Bets={mask.sum()}/{len(y_val)}")

if __name__ == "__main__":
    run_regression_v3()
