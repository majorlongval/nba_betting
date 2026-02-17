import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import brier_score_loss, accuracy_score
import sys
import os

# Add core path for imports
sys.path.append(os.path.join(os.getcwd(), 'projects/nba_betting'))
from core.auditor import BettingAuditor

def calibrate_consensus():
    print("\n--- 🏟️ JORD AUDIT: CALIBRATING T33 CONSENSUS COMMITTEE ---")
    
    # 1. Load Data
    hist_path = "projects/nba_betting/data/dual_sided_2014_2025.csv"
    gap_path = "projects/nba_betting/data/star_gaps_sharps.csv"
    
    df = pd.read_csv(hist_path)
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

    # Use Jord's 3-Stage Pipeline
    auditor = BettingAuditor(df, train_seasons=[22014, 22015, 22016, 22017, 22018, 22019, 22020, 22021, 22022], 
                            cal_season=22023, 
                            test_season=22024)
    
    # Define Features
    base_features = [c for c in auditor.df.columns if c.startswith('h_r_') or c.startswith('a_r_')]
    base_features = auditor.df[base_features].select_dtypes(include=[np.number]).columns.tolist()
    final_features = base_features + ['h_star_gap', 'a_star_gap', 'star_gap_diff', 'days_into_season']
    
    X_train = auditor.train[final_features]
    y_train = auditor.train['WIN_HOME']
    
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # 2. Train Individual Models
    print("\nTraining Neural Net...")
    model_nn = MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=1000, random_state=42, early_stopping=True)
    model_nn.fit(X_train_scaled, y_train)
    
    print("Training XGBoost...")
    model_xgb = xgb.XGBClassifier(n_estimators=500, max_depth=3, learning_rate=0.05, random_state=42)
    model_xgb.fit(X_train_scaled, y_train)
    
    # 3. Ensemble Prediction (Consensus)
    def get_consensus_probs(X_raw):
        X_scaled = scaler.transform(X_raw)
        p_nn = model_nn.predict_proba(X_scaled)[:, 1]
        p_xgb = model_xgb.predict_proba(X_scaled)[:, 1]
        return (p_nn + p_xgb) / 2

    # 4. Calibrate the Ensemble on 2023-24
    print("\n⚡ CALIBRATING ENSEMBLE (ISOTONIC)...")
    X_cal = auditor.cal[final_features]
    y_cal = auditor.cal['WIN_HOME']
    raw_probs_cal = get_consensus_probs(X_cal)
    
    from sklearn.isotonic import IsotonicRegression
    calibrator = IsotonicRegression(out_of_bounds='clip')
    calibrator.fit(raw_probs_cal, y_cal)
    
    # 5. Final Test on 2024-25 (Unseen)
    X_test = auditor.test[final_features]
    y_test = auditor.test['WIN_HOME']
    raw_probs_test = get_consensus_probs(X_test)
    cal_probs_test = calibrator.predict(raw_probs_test)
    
    # 6. Report Metrics
    acc_raw = accuracy_score(y_test, (raw_probs_test > 0.5))
    acc_cal = accuracy_score(y_test, (cal_probs_test > 0.5))
    brier_raw = brier_score_loss(y_test, raw_probs_test)
    brier_cal = brier_score_loss(y_test, cal_probs_test)
    
    print("\n" + "="*60)
    print(f"RAW ENSEMBLE Accuracy:   {acc_raw:.2%}")
    print(f"CALIBRATED Accuracy:     {acc_cal:.2%}")
    print(f"RAW Brier Score:         {brier_raw:.5f}")
    print(f"CALIBRATED Brier Score:  {brier_cal:.5f}")
    print("="*60)
    
    # Reliability Check
    from sklearn.calibration import calibration_curve
    prob_true, prob_pred = calibration_curve(y_test, cal_probs_test, n_bins=5)
    print("\n[Reliability Check]")
    for i in range(len(prob_true)):
        print(f"   Pred {prob_pred[i]:>5.1%} -> Real {prob_true[i]:>5.1%} WR")

    # 7. Save the Consensus Brain
    package = {
        'model_nn': model_nn,
        'model_xgb': model_xgb,
        'scaler': scaler,
        'features': final_features,
        'calibrator': calibrator,
        'accuracy': acc_cal,
        'brier': brier_cal,
        'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')
    }
    joblib.dump(package, "projects/nba_betting/models/consensus_committee_v1.pkl")
    print(f"\n✅ CALIBRATED CONSENSUS SAVED: projects/nba_betting/models/consensus_committee_v1.pkl")

if __name__ == "__main__":
    calibrate_consensus()
