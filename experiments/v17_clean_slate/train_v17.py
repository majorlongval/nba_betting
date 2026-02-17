import pandas as pd
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_absolute_error, accuracy_score
import joblib
import os

def train_v17_clean_slate():
    print("\n--- 🧠 PROJECT MANHATTAN: BRAIN V17 (CLEAN SLATE) ---")
    
    # 1. Load Training Data ONLY
    train_path = "projects/nba_betting/TRAINING_GROUNDS/v16_features_train_v2.csv"
    if not os.path.exists(train_path):
        print("❌ Error: Training data not found in Grounds.")
        return
    
    df = pd.read_csv(train_path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    
    # 2. SAFETY CHECK: Verify no data from 2024
    max_date = df['GAME_DATE'].max()
    print(f"Checking Training Range: {df['GAME_DATE'].min().date()} to {max_date.date()}")
    
    if max_date > pd.to_datetime("2023-10-01"):
        print("❌ LEAKAGE DETECTED! Training data contains 2024 games. Aborting.")
        return
    print("✅ RANGE VERIFIED: No 2024 data detected in Training set.")

    # 3. Select Features
    exclude = ['GAME_ID', 'GAME_DATE', 'TARGET_PTS_HOME', 'TARGET_PTS_AWAY', 'TARGET_PM_HOME', 'TARGET_COVER', 'SYNTHETIC_ML_HOME', 'SYNTHETIC_ML_AWAY']
    feature_cols = [c for c in df.columns if c not in exclude]
    
    print(f"Training on {len(feature_cols)} features: {feature_cols}")
    
    # 4. Train
    X_train = df[feature_cols]
    y_train = df['TARGET_PM_HOME']
    
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_train)
    
    print("\n🧠 Initializing V17 Neural Network...")
    brain = MLPRegressor(
        hidden_layer_sizes=(128, 64, 32),
        activation='relu',
        solver='adam',
        max_iter=1000,
        random_state=42,
        early_stopping=True
    )
    
    print("🏋️ Training starting now...")
    brain.fit(X_scaled, y_train)
    
    # 5. Save Model
    out_path = "projects/nba_betting/experiments/v17_clean_slate/v17_brain.pkl"
    joblib.dump({'model': brain, 'scaler': scaler, 'features': feature_cols}, out_path)
    print(f"\n✅ SUCCESS: V17 Brain born and saved to {out_path}")

if __name__ == "__main__":
    train_v17_clean_slate()
