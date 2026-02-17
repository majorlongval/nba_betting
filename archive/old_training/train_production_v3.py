import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
import sys
import os

# Add core path for imports
sys.path.append(os.path.join(os.getcwd(), 'projects/nba_betting'))
from core.auditor import BettingAuditor

def train_production_deep_memory_v3():
    print("\n--- 🏗️ PRODUCTION: DEEP MEMORY V3 (ENSEMBLE COMMITTEE) ---")
    
    # 1. Load Data (Updated with B2B features)
    hist_path = "projects/nba_betting/data/historical_with_b2b.csv"
    gap_path = "projects/nba_betting/data/star_gaps_sharps.csv"
    
    df = pd.read_csv(hist_path)
    gaps = pd.read_csv(gap_path)
    gaps['match_id'] = gaps['match_id'].astype(str)
    df['GAME_ID'] = df['GAME_ID'].astype(str)
    df = df.merge(gaps[['match_id', 'h_star_gap', 'a_star_gap', 'star_gap_diff']], left_on='GAME_ID', right_on='match_id', how='inner')
    df['WIN_HOME'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE_home'])
    df['SEASON_ID_home'] = df['SEASON_ID_home'].astype(int)
    
    season_starts = df.groupby('SEASON_ID_home')['GAME_DATE'].transform('min')
    df['days_into_season'] = (df['GAME_DATE'] - season_starts).dt.days

    # 2. Split
    auditor = BettingAuditor(df, train_seasons=[22014, 22015, 22016, 22017, 22018, 22019, 22020, 22021, 22022], cal_season=22023, test_season=22024)
    
    # 3. Features
    feat_df = auditor.df
    base_features = [c for c in feat_df.columns if c.startswith('h_r_') or c.startswith('a_r_')]
    base_features = feat_df[base_features].select_dtypes(include=[np.number]).columns.tolist()
    final_features = base_features + ['h_is_b2b', 'a_is_b2b', 'h_star_gap', 'a_star_gap', 'star_gap_diff', 'days_into_season']
    
    y_train = auditor.train['WIN_HOME']
    X_train = auditor.train[final_features]
    
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # 4. Train Model A: Neural Net
    print("\nTraining Neural Net Brain...")
    model_nn = MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=1000, random_state=42, early_stopping=True)
    model_nn.fit(X_train_scaled, y_train)
    
    # Platt for NN
    X_cal = scaler.transform(auditor.cal[final_features])
    probs_nn_cal = model_nn.predict_proba(X_cal)[:, 1]
    platt_nn = LogisticRegression()
    platt_nn.fit(probs_nn_cal.reshape(-1, 1), auditor.cal['WIN_HOME'])
    
    # 5. Train Model B: XGBoost
    print("Training XGBoost Witness...")
    model_xgb = xgb.XGBClassifier(n_estimators=500, max_depth=3, learning_rate=0.05, random_state=42)
    model_xgb.fit(X_train_scaled, y_train)
    
    # Platt for XGB
    probs_xgb_cal = model_xgb.predict_proba(X_cal)[:, 1]
    platt_xgb = LogisticRegression()
    platt_xgb.fit(probs_xgb_cal.reshape(-1, 1), auditor.cal['WIN_HOME'])
    
    # 6. Save Bundle
    out_path = "projects/nba_betting/models/deep_memory_v3_ENSEMBLE.pkl"
    package = {
        'model_nn': model_nn,
        'model_xgb': model_xgb,
        'scaler': scaler,
        'features': final_features,
        'platt_nn': platt_nn,
        'platt_xgb': platt_xgb,
        'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')
    }
    joblib.dump(package, out_path)
    print(f"\\n✅ ENSEMBLE PACKAGE SAVED: {out_path}")

if __name__ == "__main__":
    train_production_deep_memory_v3()
