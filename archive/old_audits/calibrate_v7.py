import pandas as pd
import numpy as np
import pickle
from sklearn.calibration import calibration_curve

def calibrate_v7_stacked():
    print("--- 🔬 WAR ROOM: MASTER BRAIN V7 (STACKED) CALIBRATION AUDIT ---")
    
    # 1. Load Models & Data
    with open('projects/nba_betting/models/moneyline_win_prob_v1.pkl', 'rb') as f:
        v1_ml = pickle.load(f)
    with open('projects/nba_betting/models/master_brain_v7_stacked.pkl', 'rb') as f:
        v7_brain = pickle.load(f)
    
    v7_model, v7_scaler, v7_features = v7_brain['model'], v7_brain['scaler'], v7_brain['features']
    
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE')
    
    # 2. Re-generate Stacked Features (Strict Shift Protocol)
    base_stats = ['PTS', 'FG_PCT', 'FG3_PCT', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'PLUS_MINUS']
    ml_features = [f'{f}_DIFF_ROLL10' for f in base_stats]
    for stat in base_stats:
        df[f'{stat}_DIFF_ROLL10'] = df[f'{stat}_ROLL10_HOME'] - df[f'{stat}_ROLL10_AWAY']
    
    df = df.dropna(subset=ml_features)
    df['ml_win_prob'] = v1_ml.predict_proba(df[ml_features])[:, 1]
    
    df['eff_diff'] = df['FG_PCT_ROLL10_HOME'] - df['FG_PCT_ROLL10_AWAY']
    df['reb_diff'] = df['REB_ROLL10_HOME'] - df['REB_ROLL10_AWAY']
    df['tov_diff'] = df['TOV_ROLL10_HOME'] - df['TOV_ROLL10_AWAY']
    
    features = ['line', 'ml_win_prob', 'eff_diff', 'reb_diff', 'tov_diff', 'PLUS_MINUS_ROLL10_HOME', 'PLUS_MINUS_ROLL10_AWAY']
    clean = df.dropna(subset=features + ['TARGET_SPREAD'])
    
    # 3. CHRONOLOGICAL HOLDOUT (Last 20%)
    split_idx = int(len(clean) * 0.8)
    test_df = clean.iloc[split_idx:].copy()
    
    X_test = v7_scaler.transform(test_df[v7_features])
    probs = v7_model.predict_proba(X_test)[:, 1]
    
    # 4. Calibration Curve
    prob_true, prob_pred = calibration_curve(test_df['TARGET_SPREAD'], probs, n_bins=5)
    
    print(f"\n[MASTER BRAIN V7 RELIABILITY - HOLDOUT TEST]")
    print(f"{'PREDICTED CONF':<15} | {'ACTUAL WIN RATE':<15}")
    print("-" * 35)
    for p_pred, p_true in zip(prob_pred, prob_true):
        print(f"{p_pred:>14.1%} | {p_true:>14.1%}")
        
    # Check profitability threshold
    print("\n[PROFITABILITY SCAN]")
    for t in [0.55, 0.60, 0.65, 0.70, 0.75]:
        matches = test_df[probs > t]
        if len(matches) < 10: continue
        win_rate = matches['TARGET_SPREAD'].mean()
        status = "✅ PROFITABLE" if win_rate > 0.524 else "❌ UNPROFITABLE"
        print(f"Conf > {t:.0%}: {win_rate:.1%} win rate ({status})")

if __name__ == "__main__":
    calibrate_v7_stacked()
