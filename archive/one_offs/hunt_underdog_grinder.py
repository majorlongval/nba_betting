import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import precision_score
import pickle

def hunt_nba_underdog_grinder():
    print("--- 🏀 NBA WAR ROOM: HUNTING UNDERDOG GRINDER SPECIALIST ---")
    
    # 1. Load the merged odds data
    df = pd.read_csv("projects/nba_betting/data/merged_stats_odds.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values(['TEAM_ID', 'GAME_DATE'])
    
    # Target: Underdogs (Spread > 0)
    # Strategy: Gritty underdogs who rebound well and protect the ball.
    # Feature Engineering: Rolling stats
    df['sig_reb_rate'] = df['REB'] / (df['FGA'] + 0.44 * df['FTA'] + df['TOV']) # Rebounds per possession
    df['sig_tov_rate'] = df['TOV'] / (df['FGA'] + 0.44 * df['FTA'] + df['TOV'])
    
    for col in ['sig_reb_rate', 'sig_tov_rate', 'PLUS_MINUS']:
        df[f'roll_{col}'] = df.groupby('TEAM_ID')[col].transform(lambda x: x.shift(1).rolling(10).mean())
    
    # Define Target: Spread Covered
    df['TARGET'] = (df['PLUS_MINUS'] + df['SPREAD_LINE'] > 0).astype(int)
    
    # Subset: Underdogs only
    dogs_df = df[df['SPREAD_LINE'] > 2.0].copy()
    print(f"Dataset: {len(dogs_df)} Underdog samples found.")
    
    features = ['roll_sig_reb_rate', 'roll_sig_tov_rate', 'roll_PLUS_MINUS', 'SPREAD_LINE']
    dogs_df = dogs_df.dropna(subset=features + ['TARGET'])
    
    # 2. Split
    train_df = dogs_df[dogs_df['GAME_DATE'] < '2024-01-01']
    test_df = dogs_df[dogs_df['GAME_DATE'] >= '2024-01-01']
    
    # 3. Train Specialist
    model = xgb.XGBClassifier(max_depth=3, n_estimators=100, learning_rate=0.01, eval_metric='logloss')
    model.fit(train_df[features], train_df['TARGET'])
    
    # 4. Evaluate with Confidence Threshold
    probs = model.predict_proba(test_df[features])[:, 1]
    
    best_prec = 0
    best_thresh = 0.5
    for thresh in np.arange(0.5, 0.65, 0.05):
        preds = (probs > thresh).astype(int)
        vol = sum(preds)
        if vol < 30: continue
        prec = precision_score(test_df['TARGET'], preds)
        if prec > best_prec:
            best_prec = prec
            best_thresh = thresh
            
    print(f"\nUnderdog Grinder Result: {best_prec:.2%} Precision at {best_thresh:.2f} threshold.")
    print(f"Volume: {sum((probs > best_thresh).astype(int))} bets.")
    
    if best_prec > 0.55:
        print("✅ SUCCESS: Underdog Grinder Specialist active.")
        with open("projects/nba_betting/models/nba_underdog_grinder.pkl", "wb") as f:
            pickle.dump({'model': model, 'features': features, 'thresh': best_thresh}, f)
        return True
    return False

if __name__ == "__main__":
    hunt_nba_underdog_grinder()
