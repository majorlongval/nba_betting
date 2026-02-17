import pandas as pd
import numpy as np
import joblib
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_absolute_error, r2_score
import sys
import os

# Add core path for imports
sys.path.append(os.path.join(os.getcwd(), 'projects/nba_betting'))
from core.auditor import BettingAuditor

def train_mov_engine_v2():
    print("\n--- 🏟️ TASK T49: MARGIN OF VICTORY (MOV) ENGINE V2 ---")
    print("--- 🔧 FEATURE FIX: B2B + REST DAYS INTEGRATION ---")
    
    # 1. Load Data
    hist_path = "projects/nba_betting/data/dual_sided_2014_2025.csv"
    gap_path = "projects/nba_betting/data/star_gaps_sharps.csv"
    
    if not os.path.exists(hist_path):
        print(f"❌ Critical Error: Data file not found: {hist_path}")
        return

    df = pd.read_csv(hist_path)
    gaps = pd.read_csv(gap_path)
    
    # Standardize & Merge
    gaps['match_id'] = gaps['match_id'].astype(str)
    df['GAME_ID'] = df['GAME_ID'].astype(str)
    df = df.merge(gaps[['match_id', 'h_star_gap', 'a_star_gap', 'star_gap_diff']], 
                 left_on='GAME_ID', right_on='match_id', how='inner')
    
    # TARGET: Home Margin (PTS_home - PTS_away)
    df['MOV_TARGET'] = df['PTS_home'] - df['PTS_away']
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE_home'])
    df['SEASON_ID_home'] = df['SEASON_ID_home'].astype(int)
    
    # Days into season
    season_starts = df.groupby('SEASON_ID_home')['GAME_DATE'].transform('min')
    df['days_into_season'] = (df['GAME_DATE'] - season_starts).dt.days

    # 2. Setup Strict Split
    all_seasons = sorted(df['SEASON_ID_home'].unique())
    train_seasons = [int(s) for s in all_seasons if s < 22023]
    cal_season = 22023
    test_season = 22024
    
    # 3. Enhanced Feature Engineering (The Fix)
    print("🔄 Engineering Rest/B2B Features...")
    
    # Calculate rest days for every game
    df = df.sort_values(['TEAM_ID_home', 'GAME_DATE'])
    
    # We need a flat list of games per team to calc rest
    # But wait, dual_sided format has one row per game (Home perspective).
    # We need to reconstruct full schedule per team.
    
    # Alternative: Use existing rolling features if they capture fatigue?
    # No, rolling averages smooth it out. We need discrete "Days Since Last Game".
    
    # Let's use the 'auditor' which has raw data access
    # But auditor standard features are rolling means.
    # We need to manually inject 'h_rest_days' and 'a_rest_days'.
    
    # Quick Rest Calc:
    # 1. Melt to team-game level
    h_sched = df[['GAME_DATE', 'TEAM_ID_home']].rename(columns={'TEAM_ID_home': 'TEAM_ID'})
    a_sched = df[['GAME_DATE', 'TEAM_ID_away']].rename(columns={'TEAM_ID_away': 'TEAM_ID'})
    full_sched = pd.concat([h_sched, a_sched]).sort_values(['TEAM_ID', 'GAME_DATE']).drop_duplicates()
    
    full_sched['prev_game'] = full_sched.groupby('TEAM_ID')['GAME_DATE'].shift(1)
    full_sched['rest_days'] = (full_sched['GAME_DATE'] - full_sched['prev_game']).dt.days - 1
    full_sched['rest_days'] = full_sched['rest_days'].fillna(3).clip(0, 5) # Cap at 5 days
    full_sched['is_b2b'] = (full_sched['rest_days'] == 0).astype(int)
    
    # Merge back
    # Home Rest
    df = df.merge(full_sched[['GAME_DATE', 'TEAM_ID', 'rest_days', 'is_b2b']], 
                 left_on=['GAME_DATE', 'TEAM_ID_home'], right_on=['GAME_DATE', 'TEAM_ID'], how='left')
    df = df.rename(columns={'rest_days': 'h_rest_days', 'is_b2b': 'h_is_b2b'}).drop(columns=['TEAM_ID'])
    
    # Away Rest
    df = df.merge(full_sched[['GAME_DATE', 'TEAM_ID', 'rest_days', 'is_b2b']], 
                 left_on=['GAME_DATE', 'TEAM_ID_away'], right_on=['GAME_DATE', 'TEAM_ID'], how='left')
    df = df.rename(columns={'rest_days': 'a_rest_days', 'is_b2b': 'a_is_b2b'}).drop(columns=['TEAM_ID'])
    
    print("   Rest features calculated.")

    # 4. Use auditor to split sets safely
    auditor = BettingAuditor(df, train_seasons=train_seasons, cal_season=cal_season, test_season=test_season)
    
    # Features
    base_features = [c for c in auditor.df.columns if c.startswith('h_r_') or c.startswith('a_r_')]
    base_features = auditor.df[base_features].select_dtypes(include=[np.number]).columns.tolist()
    
    # Add new fatigue features
    fatigue_features = ['h_rest_days', 'a_rest_days', 'h_is_b2b', 'a_is_b2b']
    final_features = base_features + ['h_star_gap', 'a_star_gap', 'star_gap_diff', 'days_into_season'] + fatigue_features
    
    print(f"   Feature Count: {len(final_features)}")
    
    # 5. Train Base Regressor (Neural Net)
    print(f"\n🧠 Training MOV Neural Net on {len(auditor.train)} games...")
    X_train = auditor.train[final_features]
    y_train = auditor.train['MOV_TARGET']
    
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_train)
    
    model = MLPRegressor(
        hidden_layer_sizes=(128, 64, 32),
        activation='relu',
        solver='adam',
        alpha=0.0001,
        max_iter=800,
        random_state=42,
        early_stopping=True
    )
    model.fit(X_scaled, y_train)
    
    # 6. Calibration (Stage 2)
    print("\n🔧 Stage 2: Calibration (2023-24)")
    X_cal = scaler.transform(auditor.cal[final_features])
    y_cal = auditor.cal['MOV_TARGET']
    preds_cal = model.predict(X_cal)
    
    mae_cal = mean_absolute_error(y_cal, preds_cal)
    std_cal = np.std(y_cal - preds_cal) 
    r2_cal = r2_score(y_cal, preds_cal)
    
    print(f"   MAE: {mae_cal:.2f} pts")
    print(f"   STD (Sigma): {std_cal:.2f} pts")
    print(f"   R2: {r2_cal:.4f}")
    
    # 7. Vault Test (Stage 3)
    print("\n🔒 Stage 3: The Vault (2024-25)")
    X_test = scaler.transform(auditor.test[final_features])
    y_test = auditor.test['MOV_TARGET']
    preds_test = model.predict(X_test)
    
    mae_test = mean_absolute_error(y_test, preds_test)
    r2_test = r2_score(y_test, preds_test)
    
    print(f"   MAE: {mae_test:.2f} pts")
    print(f"   R2: {r2_test:.4f}")

    # 8. Save Model Package
    out_path = "projects/nba_betting/models/mov_brain_v1.pkl" # Overwrite broken version
    package = {
        'model': model,
        'scaler': scaler,
        'features': final_features,
        'sigma': std_cal,
        'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')
    }
    joblib.dump(package, out_path)
    print(f"\n💾 MOV Engine V2 saved to {out_path}")

if __name__ == "__main__":
    train_mov_engine_v2()
