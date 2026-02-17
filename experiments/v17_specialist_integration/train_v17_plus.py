import pandas as pd
import numpy as np
import joblib
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler
import os

def train_v17_plus():
    print("\n--- 🧠 TRAINING V17+ (MINI-SERIES INTEGRATION) ---")
    
    path = "projects/nba_betting/experiments/v17_specialist_integration/data/train_v4.csv"
    if not os.path.exists(path): return
    
    df = pd.read_csv(path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    
    # SAFETY: Confirm no audit data
    if df['GAME_DATE'].max() > pd.to_datetime("2023-10-01"):
        print("❌ LEAKAGE! Aborting.")
        return

    exclude = ['GAME_ID', 'GAME_DATE', 'TARGET_PM', 'SYN_ML_H', 'SYN_ML_A']
    features = [c for c in df.columns if c not in exclude]
    
    print(f"Features: {features}")
    
    X = df[features]
    y = df['TARGET_PM']
    
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = MLPRegressor(hidden_layer_sizes=(128, 64, 32), random_state=42, max_iter=1000, early_stopping=True)
    model.fit(X_scaled, y)
    
    out_path = "projects/nba_betting/experiments/v17_specialist_integration/v17_plus_brain.pkl"
    joblib.dump({'model': model, 'scaler': scaler, 'features': features}, out_path)
    print(f"✅ V17+ Brain Born.")

if __name__ == "__main__":
    train_v17_plus()
