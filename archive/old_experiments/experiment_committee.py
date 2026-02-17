import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score
import sys
import os

# Add core path for imports
sys.path.append(os.path.join(os.getcwd(), 'projects/nba_betting'))
from core.auditor import BettingAuditor

def run_committee_audit():
    print("\n--- 🏟️ JORDAN AUDIT: T33 SECOND-OPINION COMMITTEE ---")
    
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

    auditor = BettingAuditor(df, train_seasons=[22014, 22015, 22016, 22017, 22018, 22019, 22020, 22021, 22022], cal_season=22023, test_season=22024)
    
    # Define Features
    feat_df = auditor.df
    base_features = [c for c in feat_df.columns if c.startswith('h_r_') or c.startswith('a_r_')]
    base_features = feat_df[base_features].select_dtypes(include=[np.number]).columns.tolist()
    final_features = base_features + ['h_star_gap', 'a_star_gap', 'star_gap_diff', 'days_into_season']
    
    y_train = auditor.train['WIN_HOME']
    X_train = auditor.train[final_features]
    
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # 2. Train Model A: Neural Net (The Champion)
    print("\nTraining Model A: Deep Neural Net...")
    model_nn = MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=1000, random_state=42, early_stopping=True)
    model_nn.fit(X_train_scaled, y_train)
    
    # 3. Train Model B: XGBoost (The Challenger)
    print("Training Model B: XGBoost Forest...")
    model_xgb = xgb.XGBClassifier(n_estimators=500, max_depth=3, learning_rate=0.05, random_state=42)
    model_xgb.fit(X_train_scaled, y_train)
    
    # 4. Final Evaluation on Unseen 2024-25
    X_test = scaler.transform(auditor.test[final_features])
    y_test = auditor.test['WIN_HOME']
    
    probs_nn = model_nn.predict_proba(X_test)[:, 1]
    probs_xgb = model_xgb.predict_proba(X_test)[:, 1]
    
    eval_df = auditor.test.copy()
    eval_df['prob_nn'] = probs_nn
    eval_df['prob_xgb'] = probs_xgb
    
    # Analysis
    eval_df['pred_nn'] = (probs_nn > 0.5).astype(int)
    eval_df['pred_xgb'] = (probs_xgb > 0.5).astype(int)
    eval_df['agreement'] = (eval_df['pred_nn'] == eval_df['pred_xgb']).astype(int)
    
    acc_nn = accuracy_score(y_test, eval_df['pred_nn'])
    acc_xgb = accuracy_score(y_test, eval_df['pred_xgb'])
    
    # COMMITTEE PICKS (Only where they agree)
    committee = eval_df[eval_df['agreement'] == 1]
    acc_committee = accuracy_score(committee['WIN_HOME'], committee['pred_nn'])
    
    # HIGH-CONFIDENCE COMMITTEE (Both > 60%)
    high_nn = (eval_df['prob_nn'] > 0.65) | (eval_df['prob_nn'] < 0.35)
    high_xgb = (eval_df['prob_xgb'] > 0.65) | (eval_df['prob_xgb'] < 0.35)
    consensus = eval_df[high_nn & high_xgb & (eval_df['agreement'] == 1)]
    
    acc_consensus = accuracy_score(consensus['WIN_HOME'], consensus['pred_nn']) if len(consensus) > 0 else 0
    
    print("\n" + "="*60)
    print(f"Neural Net Accuracy:   {acc_nn:.2%}")
    print(f"XGBoost Accuracy:      {acc_xgb:.2%}")
    print(f"Committee Accuracy:    {acc_committee:.2%} (Vol: {len(committee)} games)")
    print(f"CONSENSUS Accuracy:    {acc_consensus:.2%} (Vol: {len(consensus)} games)")
    print("="*60)
    
    if acc_consensus > 0.70:
        print("\n✅ SUCCESS: The Committee creates a high-conviction 'Golden Zone'.")
    else:
        print("\n❌ FAILED: Committee does not significantly outperform individual models.")

if __name__ == "__main__":
    run_committee_audit()
