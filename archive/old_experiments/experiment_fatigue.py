import pandas as pd
import numpy as np
import os
import sys

# Add core path for imports
sys.path.append(os.path.join(os.getcwd(), 'projects/nba_betting'))
from core.auditor import BettingAuditor

def run_fatigue_audit():
    print("\n--- 🏟️ JORDAN AUDIT: T28 TRAVEL FATIGUE (TIMEZONE DELTA) ---")
    
    # 1. Load Master History
    path = "projects/nba_betting/data/dual_sided_2014_2025.csv"
    df = pd.read_csv(path)
    
    # 2. Team-to-Timezone Mapping (Standard UTC offsets)
    # Eastern: -5, Central: -6, Mountain: -7, Pacific: -8
    tz_map = {
        'ATL': -5, 'BKN': -5, 'BOS': -5, 'CHA': -5, 'CLE': -5, 'DET': -5, 
        'IND': -5, 'MIA': -5, 'NYK': -5, 'ORL': -5, 'PHI': -5, 'TOR': -5, 'WAS': -5,
        'CHI': -6, 'DAL': -6, 'HOU': -6, 'MEM': -6, 'MIL': -6, 'NOP': -6, 
        'OKC': -6, 'SAS': -6, 'MIN': -6,
        'DEN': -7, 'UTA': -7, 'PHX': -7,
        'GSW': -8, 'LAC': -8, 'LAL': -8, 'POR': -8, 'SAC': -8
    }
    
    df['h_tz'] = df['TEAM_ABBREVIATION_home'].map(tz_map)
    df['a_tz'] = df['TEAM_ABBREVIATION_away'].map(tz_map)
    
    # Away Team's Timezone Delta
    # If Away Team is BOS (-5) and Home is LAL (-8): -5 - (-8) = +3 (Boston is 3 hours ahead)
    # They are playing "past their bedtime".
    df['a_tz_delta'] = df['a_tz'] - df['h_tz']
    
    # Feature: Extreme Jet Lag (Away Team is 3 hours ahead of local time)
    df['sig_jet_lag'] = (df['a_tz_delta'] >= 2).astype(int)
    
    # 3. Setup Auditor
    # Train: 2014-2022
    # Calibrate: 2023
    # Final Test: 2024
    all_seasons = sorted(df['SEASON_ID_home'].unique())
    train_seasons = [int(s) for s in all_seasons if s < 22023]
    cal_season = 22023
    test_season = 22024
    
    # We need the Star Gaps for the champion baseline comparison
    gap_path = "projects/nba_betting/data/star_gaps_sharps.csv"
    gaps = pd.read_csv(gap_path)
    gaps['match_id'] = gaps['match_id'].astype(str)
    df['GAME_ID'] = df['GAME_ID'].astype(str)
    df = df.merge(gaps[['match_id', 'h_star_gap', 'a_star_gap', 'star_gap_diff']], left_on='GAME_ID', right_on='match_id', how='inner')
    df['WIN_HOME'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE_home'])
    df['SEASON_ID_home'] = df['SEASON_ID_home'].astype(int)
    
    # Days into season
    season_starts = df.groupby('SEASON_ID_home')['GAME_DATE'].transform('min')
    df['days_into_season'] = (df['GAME_DATE'] - season_starts).dt.days

    auditor = BettingAuditor(df, train_seasons=train_seasons, cal_season=cal_season, test_season=test_season)
    
    # Define Features
    feat_df = auditor.df
    base_features = [c for c in feat_df.columns if c.startswith('h_r_') or c.startswith('a_r_')]
    base_features = feat_df[base_features].select_dtypes(include=[np.number]).columns.tolist()
    
    # CHAMPION (Deep Memory V2)
    champion_features = base_features + ['h_star_gap', 'a_star_gap', 'star_gap_diff', 'days_into_season']
    
    # FATIGUE-AWARE DNA
    fatigue_features = champion_features + ['a_tz_delta', 'sig_jet_lag']
    
    # 4. BATTLE
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import RobustScaler
    
    y_train = auditor.train['WIN_HOME']
    
    print("\n[🧪 TESTING CHAMPION (DEEP MEMORY V2)]")
    scaler_cham = RobustScaler()
    X_train_cham = scaler_cham.fit_transform(auditor.train[champion_features])
    model_cham = MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=1000, random_state=42, early_stopping=True)
    model_cham.fit(X_train_cham, y_train)
    res_cham = auditor.calibrate_and_test(model_cham, scaler_cham, champion_features, target_col='WIN_HOME', method='platt')
    
    print("\n[🧪 TESTING FATIGUE-AWARE (T28)]")
    scaler_fat = RobustScaler()
    X_train_fat = scaler_fat.fit_transform(auditor.train[fatigue_features])
    model_fat = MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=1000, random_state=42, early_stopping=True)
    model_fat.fit(X_train_fat, y_train)
    res_fat = auditor.calibrate_and_test(model_fat, scaler_fat, fatigue_features, target_col='WIN_HOME', method='platt')
    
    # 5. Final Report
    print("\n" + "="*60)
    print(f"CHAMPION ACCURACY:      {res_cham['accuracy']:.2%}")
    print(f"FATIGUE-AWARE ACCURACY: {res_fat['accuracy']:.2%}")
    print(f"NET IMPROVEMENT:        {(res_fat['accuracy'] - res_cham['accuracy']):+.2%}")
    print("="*60)
    
    # Check impact on specific subset: Away team traveling 2+ timezones
    print("\n[SUBSET AUDIT: HIGH JET LAG GAMES]")
    lag_mask = auditor.test['sig_jet_lag'] == 1
    lag_test = auditor.test[lag_mask]
    if len(lag_test) > 0:
        X_lag = scaler_fat.transform(lag_test[fatigue_features])
        lag_probs = res_fat['calibrator'].predict_proba(model_fat.predict_proba(X_lag)[:, 1].reshape(-1, 1))[:, 1]
        lag_acc = ( (lag_probs > 0.5) == lag_test['WIN_HOME'] ).mean()
        print(f"Accuracy on Jet Lag Subset: {lag_acc:.2%} (Total: {len(lag_test)} games)")

if __name__ == "__main__":
    run_fatigue_audit()
