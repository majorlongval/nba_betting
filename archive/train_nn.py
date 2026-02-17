import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score
import pickle
import os

def train_nba_nn_v4():
    print("--- 🧠 NBA WAR ROOM: SERIES 4 NEURAL NET ---")
    
    # 1. Load Data
    df = pd.read_csv("projects/nba_betting/data/merged_stats_odds.csv")
    
    # Data Cleaning
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE')
    
    # Define Target: Spread Covered
    # Actual Margin = PLUS_MINUS. Spread Line = SPREAD_LINE (negative if favored)
    # Covered if PLUS_MINUS + SPREAD_LINE > 0
    df['TARGET'] = (df['PLUS_MINUS'] + df['SPREAD_LINE'] > 0).astype(int)
    
    # 2. Feature Engineering (Rolling averages)
    features = ['PLUS_MINUS', 'PTS', 'REB', 'AST', 'TOV', 'FG_PCT']
    # Check if cols exist
    existing_cols = [c for c in features if c in df.columns]
    
    # Rolling 10 games
    print("Calculating rolling stats...")
    for col in existing_cols:
        df[f'{col}_roll10'] = df.groupby('TEAM_ID')[col].transform(lambda x: x.shift(1).rolling(window=10).mean())
        
    # Scale Features
    model_features = [f'{col}_roll10' for col in existing_cols]
    df = df.dropna(subset=model_features + ['TARGET'])
    
    # 3. Train/Test Split (Temporal)
    # Train: Before 2024. Test: 2024-2026.
    train_df = df[df['GAME_DATE'] < '2024-01-01']
    test_df = df[df['GAME_DATE'] >= '2024-01-01']
    
    X_train = train_df[model_features]
    y_train = train_df['TARGET']
    X_test = test_df[model_features]
    y_test = test_df['TARGET']
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 4. Train Neural Net
    print("Training MLP Classifier...")
    nn = MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation='relu',
        solver='adam',
        max_iter=500,
        random_state=42
    )
    nn.fit(X_train_scaled, y_train)
    
    # 5. Evaluate
    preds = nn.predict(X_test_scaled)
    prec = precision_score(y_test, preds)
    
    print(f"\n--- NBA NN RESULT ---")
    print(f"Precision: {prec:.4%}")
    print(f"Volume:    {len(test_df)} games")
    
    # Comparison to XGBoost (Series 3) which hit 52.1%
    if prec > 0.521:
        print("✅ SUCCESS: Neural Net found non-linear patterns XGBoost missed.")
        with open("projects/nba_betting/models/nba_series4_nn.pkl", "wb") as f:
            pickle.dump({'model': nn, 'scaler': scaler}, f)
    else:
        print("➖ Neural Net performed similar to or worse than XGBoost.")

if __name__ == "__main__":
    train_nba_nn_v4()
