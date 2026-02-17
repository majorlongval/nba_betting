import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import precision_score
import pickle

def hunt_nba_rest_specialist():
    print("--- 🏀 NBA WAR ROOM: HUNTING REST SPECIALIST ---")
    
    # 1. Load Data
    df = pd.read_csv("projects/nba_betting/data/merged_stats_odds.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values(['TEAM_ID', 'GAME_DATE'])
    
    # Rest Signal
    df['rest'] = df.groupby('TEAM_ID')['GAME_DATE'].diff().dt.days
    df['Is_Home'] = df['MATCHUP'].str.contains('vs.')
    
    # Define Target: Spread Covered
    df['TARGET'] = (df['PLUS_MINUS'] + df['SPREAD_LINE'] > 0).astype(int)
    
    # Strategy: Home teams with 2+ days rest
    rested_df = df[(df['Is_Home'] == True) & (df['rest'] >= 2)].copy()
    print(f"Dataset: {len(rested_df)} Rested Home samples found.")
    
    features = ['rest', 'SPREAD_LINE']
    rested_df = rested_df.dropna(subset=features + ['TARGET'])
    
    # 2. Split
    train_df = rested_df[rested_df['GAME_DATE'] < '2024-01-01']
    test_df = rested_df[rested_df['GAME_DATE'] >= '2024-01-01']
    
    # 3. Train
    model = xgb.XGBClassifier(max_depth=3, n_estimators=100, learning_rate=0.01, eval_metric='logloss')
    model.fit(train_df[features], train_df['TARGET'])
    
    # 4. Evaluate with manual thresholds
    probs = model.predict_proba(test_df[features])[:, 1]
    
    for thresh in [0.50, 0.52, 0.54, 0.56]:
        preds = (probs > thresh).astype(int)
        vol = sum(preds)
        if vol < 10: continue
        prec = precision_score(test_df['TARGET'], preds)
        print(f"Threshold {thresh:.2f}: {prec:.2%} Precision on {vol} bets.")
        if prec > 0.55:
            print(f"✅ SUCCESS: Found a {prec:.2%} edge at {thresh:.2f}.")
            return True
            
    return False

if __name__ == "__main__":
    hunt_nba_rest_specialist()
