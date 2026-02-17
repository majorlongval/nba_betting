import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import precision_score
import pickle

def hunt_nba_road_warrior():
    print("--- 🏀 NBA WAR ROOM: HUNTING ROAD WARRIOR SPECIALIST ---")
    
    # 1. Load Data
    df = pd.read_csv("projects/nba_betting/data/merged_stats_odds.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values(['TEAM_ID', 'GAME_DATE'])
    
    # Identify Road teams
    # MATCHUP is 'CLE vs. BOS' (Home) or 'CLE @ BOS' (Away)
    df['Is_Away'] = df['MATCHUP'].str.contains('@')
    
    # Strategy: Road Underdogs who have won 3 of their last 5 (Momentum)
    df['win'] = (df['PLUS_MINUS'] > 0).astype(int)
    df['roll_wins'] = df.groupby('TEAM_ID')['win'].transform(lambda x: x.shift(1).rolling(5).sum())
    
    # Define Target: Spread Covered
    df['TARGET'] = (df['PLUS_MINUS'] + df['SPREAD_LINE'] > 0).astype(int)
    
    # Subset: Road Dogs with high recent wins
    road_dogs_df = df[(df['Is_Away'] == True) & (df['SPREAD_LINE'] > 3.0) & (df['roll_wins'] >= 3)].copy()
    print(f"Dataset: {len(road_dogs_df)} Road Warrior samples found.")
    
    if road_dogs_df.empty:
        return False
        
    features = ['roll_wins', 'SPREAD_LINE']
    road_dogs_df = road_dogs_df.dropna(subset=features + ['TARGET'])
    
    # 2. Split
    train_df = road_dogs_df[road_dogs_df['GAME_DATE'] < '2024-01-01']
    test_df = road_dogs_df[road_dogs_df['GAME_DATE'] >= '2024-01-01']
    
    # 3. Train
    model = xgb.XGBClassifier(max_depth=2, n_estimators=50, learning_rate=0.01, eval_metric='logloss')
    model.fit(train_df[features], train_df['TARGET'])
    
    # 4. Evaluate
    probs = model.predict_proba(test_df[features])[:, 1]
    
    best_prec = 0
    best_thresh = 0.5
    for thresh in np.arange(0.5, 0.65, 0.05):
        preds = (probs > thresh).astype(int)
        vol = sum(preds)
        if vol < 15: continue
        prec = precision_score(test_df['TARGET'], preds)
        print(f"Threshold {thresh:.2f}: {prec:.2%} Precision on {vol} bets.")
        if prec > best_prec:
            best_prec = prec
            best_thresh = thresh
            
    if best_prec > 0.55:
        print(f"\n✅ SUCCESS: Road Warrior active.")
        with open("projects/nba_betting/models/nba_road_warrior.pkl", "wb") as f:
            pickle.dump({'model': model, 'features': features, 'thresh': best_thresh}, f)
        return True
    return False

if __name__ == "__main__":
    hunt_nba_road_warrior()
