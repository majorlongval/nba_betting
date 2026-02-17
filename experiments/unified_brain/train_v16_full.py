import pandas as pd
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import mean_absolute_error, accuracy_score
import joblib
import os

def train_v16_full():
    print("--- 🧠 PROJECT MANHATTAN: TRAINING BRAIN V16 (FULL CONTEXT) ---")
    
    # 1. Load Feature Store
    train_path = "projects/nba_betting/experiments/unified_brain/data/v16_features_train_v2.csv"
    if not os.path.exists(train_path):
        print("❌ Error: Feature store not found. Waiting for builder to finish...")
        return
    
    df = pd.read_csv(train_path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE').reset_index(drop=True)
    
    print(f"Loaded {len(df)} games from Feature Store.")
    
    # 2. Select Features
    # We want everything except IDs and Targets
    exclude = ['GAME_ID', 'GAME_DATE', 'TARGET_PTS_HOME', 'TARGET_PTS_AWAY', 'TARGET_PM_HOME', 'TARGET_COVER']
    feature_cols = [c for c in df.columns if c not in exclude]
    
    print(f"Input Features ({len(feature_cols)}): {feature_cols}")
    
    # 3. Define Target
    # We predict the MARGIN (Home - Away)
    # The actual margin is TARGET_PM_HOME
    target_col = 'TARGET_PM_HOME'
    
    # 4. Chronological Split (85/15)
    split_idx = int(len(df) * 0.85)
    train_df = df.iloc[:split_idx]
    val_df = df.iloc[split_idx:]
    
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    
    X_val = val_df[feature_cols]
    y_val = val_df[target_col]
    
    print(f"\n📊 Training: {len(train_df)} | Validation: {len(val_df)}")
    
    # 5. Preprocessing
    # RobustScaler is better for sports data (outliers like 40pt blowouts)
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # 6. Model Architecture
    print("\n🧠 Initializing V16 Neural Network...")
    brain = MLPRegressor(
        hidden_layer_sizes=(128, 64, 32), # Deeper network for interaction learning
        activation='relu',
        solver='adam',
        alpha=0.0001, # L2 regularization
        learning_rate_init=0.001,
        max_iter=1000,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1
    )
    
    print("🏋️ Training...")
    brain.fit(X_train_scaled, y_train)
    
    # 7. Evaluation
    preds = brain.predict(X_val_scaled)
    
    # Metrics
    mae = mean_absolute_error(y_val, preds)
    
    # Spread Accuracy
    # Did we predict the cover correctly?
    # True Outcome: Did Home Cover? (Margin + Spread > 0)
    actual_cover = (y_val + val_df['SPREAD_LINE']) > 0
    # Pred Outcome: Do we PREDICT Home Covers? (PredMargin + Spread > 0)
    pred_cover = (preds + val_df['SPREAD_LINE']) > 0
    
    acc = accuracy_score(actual_cover, pred_cover)
    
    print("\n--- 📝 REPORT CARD (FULL CONTEXT) ---")
    print(f"📉 Margin MAE:     {mae:.2f} points")
    print(f"💰 Spread Accuracy: {acc:.2%} (Target: >52.4%)")
    
    # 8. Save
    model_path = "projects/nba_betting/experiments/unified_brain/v16_full.pkl"
    joblib.dump({'model': brain, 'scaler': scaler, 'features': feature_cols}, model_path)
    print(f"\n💾 Saved to {model_path}")

if __name__ == "__main__":
    train_v16_full()
