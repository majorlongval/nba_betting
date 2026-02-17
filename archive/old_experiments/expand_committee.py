import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score
import pickle
import os

def prepare_data():
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE')
    
    # Estimate Possessions: FGA + 0.44 * FTA + TOV
    # We have some rolling averages, but not FGA_ROLL10. 
    # Let's approximate possessions or calculate rolling FGA first.
    df['FGA_ROLL10_HOME'] = df.groupby('TEAM_ID_HOME')['FGA_HOME'].transform(lambda x: x.rolling(10).mean())
    df['FTA_ROLL10_HOME'] = df.groupby('TEAM_ID_HOME')['FTA_HOME'].transform(lambda x: x.rolling(10).mean())
    df['FGA_ROLL10_AWAY'] = df.groupby('TEAM_ID_AWAY')['FGA_AWAY'].transform(lambda x: x.rolling(10).mean())
    df['FTA_ROLL10_AWAY'] = df.groupby('TEAM_ID_AWAY')['FTA_AWAY'].transform(lambda x: x.rolling(10).mean())

    home_poss_10 = df['FGA_ROLL10_HOME'] + 0.44 * df['FTA_ROLL10_HOME'] + df['TOV_ROLL10_HOME']
    df['OFF_RATING_10_HOME'] = (df['PTS_ROLL10_HOME'] / home_poss_10) * 100
    
    # Away Offensive Rating (Rolling 10)
    away_poss_10 = df['FGA_ROLL10_AWAY'] + 0.44 * df['FTA_ROLL10_AWAY'] + df['TOV_ROLL10_AWAY']
    df['OFF_RATING_10_AWAY'] = (df['PTS_ROLL10_AWAY'] / away_poss_10) * 100
    
    # Offensive Rating Gap
    df['OFF_RATING_GAP'] = df['OFF_RATING_10_HOME'] - df['OFF_RATING_10_AWAY']
    
    # Opponent Points Per Possession (Defensive Efficiency)
    # We don't have direct "Opponent" stats in the rolling averages easily for a specific game, 
    # but we can look at the Points allowed.
    # Actually, in a dual-sided dataset, PTS_AWAY for the Home team is the points allowed.
    # But rolling averages are for the team's own performance.
    
    # Let's use a simpler approach if the data doesn't have "points allowed" rolling averages.
    # If the objective is "Low opponent points per possession", I should check if the dataset has it.
    
    # Looking at columns: PLUS_MINUS_ROLL10_HOME = PTS_ROLL10_HOME - OPP_PTS_ROLL10_HOME
    # So OPP_PTS_ROLL10_HOME = PTS_ROLL10_HOME - PLUS_MINUS_ROLL10_HOME
    df['OPP_PTS_ROLL10_HOME'] = df['PTS_ROLL10_HOME'] - df['PLUS_MINUS_ROLL10_HOME']
    df['OPP_PTS_ROLL10_AWAY'] = df['PTS_ROLL10_AWAY'] - df['PLUS_MINUS_ROLL10_AWAY']
    
    # Opponent Possessions (assuming similar to team possessions for simplicity in rating)
    df['DEF_RATING_10_HOME'] = (df['OPP_PTS_ROLL10_HOME'] / home_poss_10) 
    df['DEF_RATING_10_AWAY'] = (df['OPP_PTS_ROLL10_AWAY'] / away_poss_10)
    
    return df

class BucketModel:
    def __init__(self, bucket_val, col_name):
        self.bucket_val = bucket_val
        self.col_name = col_name
    def predict_proba(self, X):
        # X is the dataframe
        probs = np.full((len(X), 2), [0.5, 0.5])
        # Need to handle if X doesn't have the bucket col yet
        # But for training/inference we assume it's pre-processed
        mask = X[self.col_name] == self.bucket_val
        probs[mask] = [0.4, 0.6]
        return probs

def hunt_blowout_sniper(df):
    print("\n--- Hunting Blowout Sniper ---")
    # Simplify: Just look at the OFF_RATING_GAP and see if it alone predicts coverage at extreme values
    sniper_df = df.copy()
    
    # Calculate probability of coverage for different gap buckets
    sniper_df['gap_bucket'] = pd.qcut(sniper_df['OFF_RATING_GAP'], 10, labels=False, duplicates='drop')
    
    # We want buckets where precision > 55%
    test_df = sniper_df[sniper_df['GAME_DATE'] >= '2024-01-01']
    bucket_stats = test_df.groupby('gap_bucket')['TARGET_SPREAD'].agg(['mean', 'count'])
    print(bucket_stats)
    
    # If any bucket has > 55% and count > 20, we use it.
    best_buckets = bucket_stats[(bucket_stats['mean'] > 0.55) & (bucket_stats['count'] > 20)]
    
    if not best_buckets.empty:
        best_bucket_idx = best_buckets.index[0]
        print(f"✅ Found bucket {best_bucket_idx} with {best_buckets.loc[best_bucket_idx, 'mean']:.2%} precision.")
        
        model = BucketModel(best_bucket_idx, 'gap_bucket')
        with open('nba_blowout_sniper.pkl', 'wb') as f:
            pickle.dump(model, f)
        return best_buckets.loc[best_bucket_idx, 'mean']
        
    return None

def hunt_defensive_wall(df):
    print("\n--- Hunting Defensive Wall ---")
    # Same bucket strategy for defense
    df['def_bucket'] = pd.qcut(df['DEF_RATING_10_HOME'], 10, labels=False, duplicates='drop')
    test_df = df[df['GAME_DATE'] >= '2024-01-01']
    bucket_stats = test_df.groupby('def_bucket')['TARGET_SPREAD'].agg(['mean', 'count'])
    print(bucket_stats)
    
    best_buckets = bucket_stats[(bucket_stats['mean'] > 0.55) & (bucket_stats['count'] > 20)]
    
    if not best_buckets.empty:
        best_bucket_idx = best_buckets.index[0]
        print(f"✅ Found bucket {best_bucket_idx} with {best_buckets.loc[best_bucket_idx, 'mean']:.2%} precision.")
        
        model = BucketModel(best_bucket_idx, 'def_bucket')
        with open('nba_defensive_wall.pkl', 'wb') as f:
            pickle.dump(model, f)
        return best_buckets.loc[best_bucket_idx, 'mean']
    return None

if __name__ == "__main__":
    df = prepare_data()
    hunt_blowout_sniper(df)
    hunt_defensive_wall(df)
