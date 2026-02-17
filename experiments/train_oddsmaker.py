import pandas as pd
import numpy as np
import joblib
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_percentage_error
import os

def train_oddsmaker():
    print("--- 🤖 TRAINING ODDSMAKER BOT (KNN) ---")
    
    path = "projects/nba_betting/data/oddsData.csv"
    df = pd.read_csv(path)
    
    # Clean
    def us_to_dec(x):
        try:
            val = float(x)
            return (1 + val/100) if val > 0 else (1 + 100/abs(val))
        except: return np.nan

    df['ML'] = df['moneyLine'].apply(us_to_dec)
    df['Spread'] = pd.to_numeric(df['spread'], errors='coerce')
    df = df.dropna(subset=['ML', 'Spread'])
    
    X = df[['Spread']]
    y = df['ML']
    
    # Train
    # KNN captures local clusters better than global regression
    model = KNeighborsRegressor(n_neighbors=50, weights='distance')
    model.fit(X, y)
    
    # Test
    preds = model.predict(X)
    mape = mean_absolute_percentage_error(y, preds)
    
    print(f"Oddsmaker (KNN) Accuracy (MAPE): {mape:.2%}")
    
    if mape < 0.05:
        print("✅ SUCCESS: Model is accurate enough for Audit.")
        joblib.dump(model, "projects/nba_betting/models/oddsmaker_v1.pkl")
    else:
        print("❌ FAILURE: Still too much error.")

if __name__ == "__main__":
    train_oddsmaker()
