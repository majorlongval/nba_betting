import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import os
from sklearn.preprocessing import RobustScaler

def train_v18_robust():
    print("\n--- 🧠 PROJECT MANHATTAN: V18 ROBUST TRAINING ---")
    
    # 1. Load Data
    train_path = "projects/nba_betting/TRAINING_GROUNDS/v16_features_train_v2.csv"
    if not os.path.exists(train_path):
        print(f"❌ Error: File not found at {train_path}")
        return

    print(f"Loading data from {train_path}...")
    df = pd.read_csv(train_path)
    
    # 2. Preprocessing
    # Drop rows with NaNs if any
    initial_len = len(df)
    df = df.dropna()
    print(f"Dropped {initial_len - len(df)} rows with missing values.")

    # Define Features
    # Exclude metadata and targets
    exclude_cols = [
        'GAME_ID', 'GAME_DATE', 
        'SYNTHETIC_ML_HOME', 'SYNTHETIC_ML_AWAY', 
        'TARGET_PTS_HOME', 'TARGET_PTS_AWAY', 'TARGET_PM_HOME', 'TARGET_COVER',
        'SPREAD_LINE' # Removing SPREAD_LINE to force model to rely on stats (Clean Slate)
    ]
    
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    print(f"Training with {len(feature_cols)} features: {feature_cols}")

    X = df[feature_cols]
    y = (df['TARGET_PM_HOME'] > 0).astype(int) # 1 if Home Wins, 0 if Away Wins

    # 3. Scaling (RobustScaler)
    print("Applying RobustScaler...")
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 4. Train XGBoost Model
    print("Training XGBoost Classifier...")
    # Using conservative params to prevent overfitting, similar to V17 but robust
    model = xgb.XGBClassifier(
        n_estimators=500, 
        max_depth=3, 
        learning_rate=0.05, 
        random_state=42,
        eval_metric='logloss'
    )
    model.fit(X_scaled, y)
    
    # 5. Save Artifacts
    out_dir = "projects/nba_betting/experiments/v17_clean_slate"
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
        
    model_path = os.path.join(out_dir, "v18_brain.pkl")
    scaler_path = os.path.join(out_dir, "v18_scaler.pkl")
    
    # Save Model (saving the object itself, or a dictionary if metadata needed)
    # Saving dictionary to keep feature names handy for inference debugging
    joblib.dump({
        'model': model, 
        'features': feature_cols
    }, model_path)
    
    # Save Scaler
    joblib.dump(scaler, scaler_path)
    
    print(f"✅ SUCCESS: Model saved to {model_path}")
    print(f"✅ SUCCESS: Scaler saved to {scaler_path}")

if __name__ == "__main__":
    train_v18_robust()
