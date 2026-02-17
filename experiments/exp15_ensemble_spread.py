import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
from sklearn.metrics import precision_score, accuracy_score
import os

def kelly_criterion(p, odds):
    if odds <= 1: return 0
    b = odds - 1
    q = 1 - p
    f_star = (b * p - q) / b
    return max(0, f_star)

def experiment_15_v17_cascading_spread():
    print("\n--- 🧪 EXPERIMENT #15: CASCADING V17 INTO XGBOOST SPREAD ---")
    
    # 1. Load V17 (Generalist)
    v17_path = "projects/nba_betting/experiments/v17_clean_slate/v17_brain.pkl"
    v17_data = joblib.load(v17_path)
    v17_model = v17_data['model']
    v17_scaler = v17_data['scaler']
    v17_features = v17_data['features']
    
    # 2. Load Training Data
    train_path = "projects/nba_betting/TRAINING_GROUNDS/v16_features_train_v2.csv"
    train_df = pd.read_csv(train_path)
    train_df['GAME_DATE'] = pd.to_datetime(train_df['GAME_DATE'])
    
    # 3. Generate V17 Testimony for Training Set
    print("Generating V17 Testimony for Training Set...")
    X_v17_train = v17_scaler.transform(train_df[v17_features])
    train_df['V17_PRED_MARGIN'] = v17_model.predict(X_v17_train)
    
    # Define Target: Did Home Cover? (Actual + Spread > 0)
    train_df['SPREAD_TARGET'] = (train_df['TARGET_PM_HOME'] + train_df['SPREAD_LINE'] > 0).astype(int)
    
    # 4. Define Spread Model Features (V17 + Market Signals)
    spread_features = ['V17_PRED_MARGIN', 'SPREAD_LINE', 'DIFF_PTS', 'DIFF_EFF', 'DIFF_PM', 'DIFF_REST', 'DIFF_STREAK']
    
    # 5. Train XGBoost Spread Model
    print("Training XGBoost Spread Model...")
    params = {
        'n_estimators': 300,
        'max_depth': 3,
        'learning_rate': 0.05,
        'random_state': 42,
        'objective': 'binary:logistic',
        'eval_metric': 'logloss'
    }
    xgb_model = xgb.XGBClassifier(**params)
    xgb_model.fit(train_df[spread_features], train_df['SPREAD_TARGET'])
    
    # 6. Audit on THE VAULT (2023-24 Holdout)
    audit_path = "projects/nba_betting/THE_VAULT_LOCKED/v16_features_audit_v2.csv"
    audit_df = pd.read_csv(audit_path)
    audit_df['GAME_DATE'] = pd.to_datetime(audit_df['GAME_DATE'])
    
    # Generate V17 Testimony for Audit Set
    print("Generating V17 Testimony for Audit Set...")
    X_v17_audit = v17_scaler.transform(audit_df[v17_features])
    audit_df['V17_PRED_MARGIN'] = v17_model.predict(X_v17_audit)
    
    # Generate Spread Predictions
    print("Running Ensemble Predictions...")
    audit_df['SPREAD_PROB'] = xgb_model.predict_proba(audit_df[spread_features])[:, 1]
    audit_df['SPREAD_TARGET'] = (audit_df['TARGET_PM_HOME'] + audit_df['SPREAD_LINE'] > 0).astype(int)
    
    # 7. Financial Simulation (Spread Only)
    bankroll = 1000.00
    wins = 0
    losses = 0
    
    dates = sorted(audit_df['GAME_DATE'].unique())
    for date in dates:
        slate = audit_df[audit_df['GAME_DATE'] == date]
        potential = []
        for _, row in slate.iterrows():
            prob = row['SPREAD_PROB']
            if prob > 0.524:
                f = kelly_criterion(prob, 1.91) * 0.25
                if f > 0: potential.append({'odds': 1.91, 'f': f, 'win': row['SPREAD_TARGET'] == 1})
            elif (1-prob) > 0.524:
                f = kelly_criterion(1-prob, 1.91) * 0.25
                if f > 0: potential.append({'odds': 1.91, 'f': f, 'win': row['SPREAD_TARGET'] == 0})

        if not potential: continue
        total_f = sum(b['f'] for b in potential)
        scale = 0.10 / total_f if total_f > 0.10 else 1.0
        
        for b in potential:
            stake = bankroll * b['f'] * scale
            if b['win']:
                bankroll += stake * (b['odds'] - 1)
                wins += 1
            else:
                bankroll -= stake
                losses += 1

    print(f"\n--- 💰 ENSEMBLE SPREAD RESULTS ---")
    print(f"Final Bankroll: ${bankroll:.2f}")
    print(f"Total ROI:     {((bankroll-1000)/1000):.2%}")
    acc = accuracy_score(audit_df['SPREAD_TARGET'], (audit_df['SPREAD_PROB'] > 0.5).astype(int))
    print(f"Accuracy:      {acc:.2%}")
    
    # Precision Check (>60% confidence)
    high_conf = audit_df[(audit_df['SPREAD_PROB'] > 0.60) | (audit_df['SPREAD_PROB'] < 0.40)]
    if not high_conf.empty:
        high_conf_wins = ((high_conf['SPREAD_PROB'] > 0.60) & (high_conf['SPREAD_TARGET'] == 1)) | \
                         ((high_conf['SPREAD_PROB'] < 0.40) & (high_conf['SPREAD_TARGET'] == 0))
        print(f"Precision (>60% Conf): {high_conf_wins.mean():.2%} ({len(high_conf)} games)")

if __name__ == "__main__":
    experiment_15_v17_cascading_spread()
