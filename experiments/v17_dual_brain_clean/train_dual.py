import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import os

def train_dual_clean():
    print("\n--- 🧠 EXPERIMENT: DUAL BRAIN (CLEAN SLATE) ---")
    
    # 1. Load Clean Training Data
    train_path = "projects/nba_betting/TRAINING_GROUNDS/v16_features_train_v2.csv"
    df = pd.read_csv(train_path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    
    # 2. Select Features (Same as V17 for fair comparison)
    exclude = ['GAME_ID', 'GAME_DATE', 'TARGET_PTS_HOME', 'TARGET_PTS_AWAY', 'TARGET_PM_HOME', 'TARGET_COVER', 'SYNTHETIC_ML_HOME', 'SYNTHETIC_ML_AWAY']
    feature_cols = [c for c in df.columns if c not in exclude]
    
    X = df[feature_cols]
    
    # 3. Train Model A: Moneyline (Win/Loss)
    print("Training Clean ML Model...")
    y_ml = (df['TARGET_PM_HOME'] > 0).astype(int)
    model_ml = xgb.XGBClassifier(n_estimators=500, max_depth=3, learning_rate=0.05, random_state=42)
    model_ml.fit(X, y_ml)
    
    # 4. Train Model B: Spread (Cover/No Cover)
    print("Training Clean Spread Model...")
    y_spread = df['TARGET_COVER']
    model_spread = xgb.XGBClassifier(n_estimators=500, max_depth=3, learning_rate=0.05, random_state=42)
    model_spread.fit(X, y_spread)
    
    # 5. Save
    out_dir = "projects/nba_betting/experiments/v17_dual_brain_clean"
    joblib.dump({'model': model_ml, 'features': feature_cols}, f"{out_dir}/model_ml_clean.pkl")
    joblib.dump({'model': model_spread, 'features': feature_cols}, f"{out_dir}/model_spread_clean.pkl")
    
    print(f"✅ SUCCESS: Dual Brain (Clean) saved to {out_dir}")

if __name__ == "__main__":
    train_dual_clean()
