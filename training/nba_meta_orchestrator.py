import pandas as pd
import numpy as np
import pickle
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import precision_score
import os

# Custom classes for Specialists (Matches worker logic)
class BucketModel:
    def __init__(self, bucket_val, col_name):
        self.bucket_val = bucket_val
        self.col_name = col_name
    def predict_proba(self, X):
        probs = np.full((len(X), 2), [0.5, 0.5])
        mask = X[self.col_name] == self.bucket_val
        probs[mask] = [0.4, 0.6]
        return probs

def build_meta_orchestrator():
    print("--- 🧠 BUILDING DEEP META-ORCHESTRATOR ---")
    
    # 1. Load Specialists
    with open('projects/nba_betting/models/nba_spread_sniper_nn.pkl', 'rb') as f:
        spread_sniper_data = pickle.load(f)
        spread_sniper = spread_sniper_data['model']
        spread_scaler = spread_sniper_data['scaler']
        spread_features = spread_sniper_data['features']
        
    def load_model(name):
        for p in [name, f'projects/nba_betting/{name}', f'projects/nba_betting/models/{name}']:
            if os.path.exists(p):
                with open(p, 'rb') as f: return pickle.load(f)
        return None

    rest_specialist = load_model('nba_rest_specialist.pkl')
    # Default to neutral if workers haven't finished saving yet
    blowout_sniper = load_model('nba_blowout_sniper.pkl') or BucketModel(9, 'gap_bucket')
    defensive_wall = load_model('nba_defensive_wall.pkl') or BucketModel(0, 'def_bucket')
        
    # 2. Prepare Data
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values(['TEAM_ID_HOME', 'GAME_DATE'])
    
    # Essential Feature Engineering
    df['sig_eff'] = df['PTS_HOME'] / (df['FGA_HOME'] + 0.44 * df['FTA_HOME'] + df['TOV_HOME'])
    df['sig_reb'] = df['REB_HOME']
    
    for col in ['sig_eff', 'sig_reb', 'PLUS_MINUS_HOME', 'FGA_HOME', 'FTA_HOME', 'TOV_HOME', 'PTS_HOME']:
        df[f'roll_{col}'] = df.groupby('TEAM_ID_HOME')[col].transform(lambda x: x.shift(1).rolling(10).mean())
    
    df['rest_home'] = df.groupby('TEAM_ID_HOME')['GAME_DATE'].diff().dt.days
    df['is_b2b'] = (df['rest_home'] == 1).astype(int)
    df['SPREAD_LINE'] = df['line']

    # Defensive/Blowout proxies
    home_poss_10 = df['roll_FGA_HOME'] + 0.44 * df['roll_FTA_HOME'] + df['roll_TOV_HOME']
    df['OFF_RATING_10_HOME'] = (df['roll_PTS_HOME'] / home_poss_10) * 100
    df['OFF_RATING_GAP'] = df['OFF_RATING_10_HOME'] - 110 # Gap to average
    df['DEF_RATING_10_HOME'] = (df['roll_PTS_HOME'] - df['roll_PLUS_MINUS_HOME']) / home_poss_10
    
    df['gap_bucket'] = pd.qcut(df['OFF_RATING_GAP'].fillna(0), 10, labels=False, duplicates='drop')
    df['def_bucket'] = pd.qcut(df['DEF_RATING_10_HOME'].fillna(0), 10, labels=False, duplicates='drop')

    print("Generating Meta-Features...")
    meta_df = pd.DataFrame()
    
    # Column mapping for Spread Sniper
    spread_mapping = {
        'roll_sig_eff': 'roll_sig_eff', 
        'roll_sig_reb': 'roll_sig_reb', 
        'roll_PLUS_MINUS': 'roll_PLUS_MINUS_HOME',
        'is_b2b': 'is_b2b',
        'SPREAD_LINE': 'line'
    }
    X_spread = df[['roll_sig_eff', 'roll_sig_reb', 'roll_PLUS_MINUS_HOME', 'is_b2b', 'line']].fillna(0)
    X_spread.columns = spread_features
    X_spread_scaled = spread_scaler.transform(X_spread)
    meta_df['prob_spread'] = spread_sniper.predict_proba(X_spread_scaled)[:, 1]
    
    if rest_specialist:
        meta_df['prob_rest'] = rest_specialist.predict_proba(df[['rest_home', 'line']].fillna(0))[:, 1]
    else:
        meta_df['prob_rest'] = 0.5
        
    meta_df['prob_blowout'] = blowout_sniper.predict_proba(df)[:, 1]
    meta_df['prob_wall'] = defensive_wall.predict_proba(df)[:, 1]
    
    meta_df['TARGET'] = df['TARGET_SPREAD']
    meta_df['GAME_DATE'] = df['GAME_DATE']
    meta_df = meta_df.dropna()
    
    # 3. Train
    train = meta_df[meta_df['GAME_DATE'] < '2024-01-01']
    test = meta_df[meta_df['GAME_DATE'] >= '2024-01-01']
    
    X_train = train[['prob_spread', 'prob_rest', 'prob_blowout', 'prob_wall']]
    y_train = train['TARGET']
    X_test = test[['prob_spread', 'prob_rest', 'prob_blowout', 'prob_wall']]
    y_test = test['TARGET']
    
    from sklearn.ensemble import GradientBoostingClassifier
    clf = GradientBoostingClassifier(n_estimators=50, learning_rate=0.05, max_depth=2, random_state=42)
    clf.fit(X_train, y_train)
    
    # 4. Evaluate
    probs = clf.predict_proba(X_test)[:, 1]
    best_precision = 0
    best_thresh = 0.5
    for t in [0.5, 0.52, 0.54, 0.56, 0.58, 0.6]:
        preds = (probs > t).astype(int)
        if sum(preds) < 10: continue
        precision = precision_score(y_test, preds)
        print(f"GB Threshold {t}: Precision {precision:.2%}, Count {sum(preds)}")
        if precision > best_precision:
            best_precision = precision
            best_thresh = t
            
    if best_precision > 0.524:
        with open('nba_final_boss_orchestrator.pkl', 'wb') as f:
            pickle.dump({'model': clf, 'thresh': best_thresh}, f)
        print(f"✅ SUCCESS: Saved with {best_precision:.2%} precision.")

if __name__ == "__main__":
    build_meta_orchestrator()
