import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score

def run_historical_bias_check():
    print("\n--- Starting Series 5: Historical Bias Engine ---")
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE')
    
    # Target: Did the Home Team Cover?
    df['COVERED'] = (df['PLUS_MINUS_HOME'] + df['line'] > 0).astype(int)
    
    # Feature Engineering: The "Market Sentiment"
    # We want to know if the market is overvaluing certain teams.
    # We calculate the "Market Error" for each team in their last 5 games.
    # Error = Actual Result - Market Spread
    df['MARKET_ERROR'] = df['PLUS_MINUS_HOME'] + df['line']
    
    # Home Team's market error in last 5 games
    df['HOME_TEAM_BIAS'] = df.groupby('TEAM_ID_HOME')['MARKET_ERROR'].transform(lambda x: x.shift(1).rolling(10).mean())
    # Away Team's market error in last 5 games
    df['AWAY_TEAM_BIAS'] = df.groupby('TEAM_ID_AWAY')['MARKET_ERROR'].transform(lambda x: x.shift(1).rolling(10).mean())
    
    feature_cols = ['HOME_TEAM_BIAS', 'AWAY_TEAM_BIAS', 'line']
    df = df.dropna(subset=feature_cols + ['COVERED'])
    
    X = df[feature_cols]
    y = df['COVERED']
    
    train_idx = int(len(df) * 0.7)
    X_train, y_train = X.iloc[:train_idx], y.iloc[:train_idx]
    X_val, y_val = X.iloc[train_idx:], y.iloc[train_idx:]
    
    model = LogisticRegression().fit(X_train, y_train)
    probs = model.predict_proba(X_val)[:, 1]
    
    print("\nEvaluating Market Correction (Confidence):")
    for thresh in [0.5, 0.52, 0.54]:
        mask = (probs > thresh) | (probs < (1 - thresh))
        if mask.sum() > 0:
            preds = (probs[mask] > 0.5).astype(int)
            prec = precision_score(y_val[mask], preds)
            print(f"Confidence {thresh*100:.0f}%: Prec={prec:.4f}, Bets={mask.sum()}/{len(y_val)}")

if __name__ == "__main__":
    run_historical_bias_check()
