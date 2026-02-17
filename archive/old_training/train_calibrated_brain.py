import pandas as pd
import numpy as np
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, brier_score_loss
from sklearn.calibration import calibration_curve
import sys
import os

# Add core path
sys.path.append(os.path.join(os.getcwd(), 'projects/nba_betting'))
from core.auditor import BettingAuditor

def train_and_calibrate_brain():
    print("--- 🧠 BUILDING T51: AUGMENTED BRAIN (V3 + MOV) + PLATT CALIBRATION ---")
    
    # 1. Load Data
    hist_path = "projects/nba_betting/data/dual_sided_2014_2025.csv"
    gap_path = "projects/nba_betting/data/star_gaps_sharps.csv"
    
    df = pd.read_csv(hist_path)
    gaps = pd.read_csv(gap_path)
    gaps['match_id'] = gaps['match_id'].astype(str)
    df['GAME_ID'] = df['GAME_ID'].astype(str)
    df = df.merge(gaps[['match_id', 'h_star_gap', 'a_star_gap', 'star_gap_diff']], 
                 left_on='GAME_ID', right_on='match_id', how='inner')
    
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE_home'])
    df['SEASON_ID_home'] = df['SEASON_ID_home'].astype(int)
    season_starts = df.groupby('SEASON_ID_home')['GAME_DATE'].transform('min')
    df['days_into_season'] = (df['GAME_DATE'] - season_starts).dt.days

    # 2. Inject Rest Logic
    print("🔄 Injecting Rest Features...")
    h_sched = df[['GAME_DATE', 'TEAM_ID_home']].rename(columns={'TEAM_ID_home': 'TEAM_ID'})
    a_sched = df[['GAME_DATE', 'TEAM_ID_away']].rename(columns={'TEAM_ID_away': 'TEAM_ID'})
    full_sched = pd.concat([h_sched, a_sched]).sort_values(['TEAM_ID', 'GAME_DATE']).drop_duplicates()
    
    full_sched['prev_game'] = full_sched.groupby('TEAM_ID')['GAME_DATE'].shift(1)
    full_sched['rest_days'] = (full_sched['GAME_DATE'] - full_sched['prev_game']).dt.days - 1
    full_sched['rest_days'] = full_sched['rest_days'].fillna(3).clip(0, 5)
    full_sched['is_b2b'] = (full_sched['rest_days'] == 0).astype(int)
    
    df = df.merge(full_sched[['GAME_DATE', 'TEAM_ID', 'rest_days', 'is_b2b']], 
                 left_on=['GAME_DATE', 'TEAM_ID_home'], right_on=['GAME_DATE', 'TEAM_ID'], how='left')
    df = df.rename(columns={'rest_days': 'h_rest_days', 'is_b2b': 'h_is_b2b'}).drop(columns=['TEAM_ID'])
    
    df = df.merge(full_sched[['GAME_DATE', 'TEAM_ID', 'rest_days', 'is_b2b']], 
                 left_on=['GAME_DATE', 'TEAM_ID_away'], right_on=['GAME_DATE', 'TEAM_ID'], how='left')
    df = df.rename(columns={'rest_days': 'a_rest_days', 'is_b2b': 'a_is_b2b'}).drop(columns=['TEAM_ID'])

    # 3. Load MOV Engine
    mov_path = "projects/nba_betting/models/mov_brain_v1.pkl"
    if not os.path.exists(mov_path):
        print(f"❌ MOV Engine not found: {mov_path}")
        return
    mov_package = joblib.load(mov_path)
    mov_model = mov_package['model']
    mov_scaler = mov_package['scaler']
    mov_features = mov_package['features']
    
    # 4. Engineer Features (Standard Rolling Stats)
    print("🔄 Engineering Rolling 10 features for MOV...")
    temp_auditor = BettingAuditor(df, train_seasons=[], cal_season=None, test_season=None)
    df = temp_auditor.df 
    
    # 5. Generate MOV Signal
    print("🔮 Generating MOV Signal...")
    for f in mov_features:
        if f not in df.columns:
            df[f] = 0 # Safe fallback
            
    # Drop rows with NaN (rolling window startup)
    df = df.dropna(subset=mov_features) 
    
    X_mov = mov_scaler.transform(df[mov_features])
    df['mov_signal'] = mov_model.predict(X_mov)
    
    # 6. Setup Auditor Split for Training
    # We will use strict separation:
    # Train: < 2023
    # Cal: 2023
    # Test: 2024
    
    auditor = BettingAuditor(df, train_seasons=[22014, 22015, 22016, 22017, 22018, 22019, 22020, 22021, 22022], 
                             cal_season=22023, test_season=22024)
    
    # Define features based on auditor output
    base_features = [c for c in df.columns if c.startswith('h_r_') or c.startswith('a_r_')]
    fatigue_features = ['h_rest_days', 'a_rest_days', 'h_is_b2b', 'a_is_b2b']
    final_features = base_features + ['h_star_gap', 'a_star_gap', 'star_gap_diff', 'days_into_season'] + fatigue_features + ['mov_signal']
    
    print(f"   Augmented Feature Count: {len(final_features)}")
    
    # Ensure Target Column exists
    if 'WIN_HOME' not in auditor.train.columns:
        if 'WL_home' in auditor.train.columns:
            print("🔄 Generating WIN_HOME target...")
            auditor.train['WIN_HOME'] = (auditor.train['WL_home'] == 'W').astype(int)
            auditor.cal['WIN_HOME'] = (auditor.cal['WL_home'] == 'W').astype(int)
            auditor.test['WIN_HOME'] = (auditor.test['WL_home'] == 'W').astype(int)
        else:
            print("❌ Critical: No target column found.")
            return

    # 7. Train Binary Brain (Win/Loss)
    print(f"\n🧠 Training Augmented Binary Brain on {len(auditor.train)} games...")
    X_train = auditor.train[final_features]
    y_train = auditor.train['WIN_HOME']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    
    model = MLPClassifier(
        hidden_layer_sizes=(64, 32, 16),
        activation='relu',
        solver='adam',
        alpha=0.0001,
        max_iter=500,
        random_state=42,
        early_stopping=True
    )
    model.fit(X_scaled, y_train)
    
    # 8. Calibration Phase (Using Auditor Method)
    # The 'calibrate_and_test' method handles Stage 2 -> Stage 3 logic
    print("\n⚖️ Running Calibration & Test Pipeline...")
    results = auditor.calibrate_and_test(model, scaler, final_features, target_col='WIN_HOME', method='platt')
    
    # 9. Save Calibrated Package
    # We save the WHOLE package: Base Model + Calibrator
    out_path = "projects/nba_betting/models/nba_brain_v3_augmented_calibrated.pkl"
    package = {
        'model': model,
        'scaler': scaler,
        'features': final_features,
        'calibrator': results['calibrator'],
        'calibration_method': 'platt',
        'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')
    }
    joblib.dump(package, out_path)
    print(f"\n💾 Calibrated Augmented Brain saved to {out_path}")

if __name__ == "__main__":
    train_and_calibrate_brain()
