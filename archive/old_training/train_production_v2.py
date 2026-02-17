import pandas as pd
import numpy as np
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
import sys
import os

# Add core path for imports
sys.path.append(os.path.join(os.getcwd(), 'projects/nba_betting'))
from core.auditor import BettingAuditor

def train_production_deep_memory_v2():
    print("\n--- 🏗️ PRODUCTION: DEEP MEMORY V2 (REGIME-AWARE) ---")
    
    # 1. Load Data
    hist_path = "projects/nba_betting/data/dual_sided_2014_2025.csv"
    gap_path = "projects/nba_betting/data/star_gaps_sharps.csv"
    
    df = pd.read_csv(hist_path)
    gaps = pd.read_csv(gap_path)
    
    # Standardize
    gaps['match_id'] = gaps['match_id'].astype(str)
    df['GAME_ID'] = df['GAME_ID'].astype(str)
    df = df.merge(gaps[['match_id', 'h_star_gap', 'a_star_gap', 'star_gap_diff']], left_on='GAME_ID', right_on='match_id', how='inner')
    df['WIN_HOME'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE_home'])
    df['SEASON_ID_home'] = df['SEASON_ID_home'].astype(int)

    # 2. FEATURE ENGINEERING: Days into Season (T25)
    season_starts = df.groupby('SEASON_ID_home')['GAME_DATE'].transform('min')
    df['days_into_season'] = (df['GAME_DATE'] - season_starts).dt.days

    # 3. Split
    all_seasons = sorted(df['SEASON_ID_home'].unique())
    train_seasons = [int(s) for s in all_seasons if s < 22023]
    cal_season = 22023
    test_season = 22024
    
    auditor = BettingAuditor(df, train_seasons=train_seasons, cal_season=cal_season, test_season=test_season)
    
    # 4. Features
    feat_df = auditor.df
    base_features = [c for c in feat_df.columns if c.startswith('h_r_') or c.startswith('a_r_')]
    base_features = feat_df[base_features].select_dtypes(include=[np.number]).columns.tolist()
    final_features = base_features + ['h_star_gap', 'a_star_gap', 'star_gap_diff', 'days_into_season']
    
    # 5. Train Stage 1 (Base Model)
    print(f"Training Base Neural Net on {len(auditor.train)} games...")
    X_train = auditor.train[final_features]
    y_train = auditor.train['WIN_HOME']
    
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_train)
    
    model = MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=1000, random_state=42, early_stopping=True)
    model.fit(X_scaled, y_train)
    
    # 6. Train Stage 2 (Platt Calibrator)
    print("Calibrating via Platt Scaling (Logistic)...")
    X_cal = scaler.transform(auditor.cal[final_features])
    cal_raw_probs = model.predict_proba(X_cal)[:, 1]
    
    calibrator = LogisticRegression()
    calibrator.fit(cal_raw_probs.reshape(-1, 1), auditor.cal['WIN_HOME'])
    
    # 7. Save Production Bundle
    out_path = "projects/nba_betting/models/deep_memory_v2_PLATT.pkl"
    package = {
        'model': model,
        'scaler': scaler,
        'features': final_features,
        'calibrator': calibrator,
        'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')
    }
    joblib.dump(package, out_path)
    print(f"\n✅ PACKAGE SAVED: {out_path}")

if __name__ == "__main__":
    train_production_deep_memory_v2()
