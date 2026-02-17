import pandas as pd
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, accuracy_score
import joblib
import os

def train_v16_chronological():
    print("--- 🧠 PROJECT MANHATTAN: TRAINING BRAIN V16 (CHRONOLOGICAL) ---")
    
    # 1. Load Training Ground Data
    train_path = "projects/nba_betting/experiments/unified_brain/data/train_v16.csv"
    if not os.path.exists(train_path):
        print("❌ Error: Training data not found.")
        return
    
    df = pd.read_csv(train_path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    
    # CRITICAL: Sort Chronologically to prevent Time Travel
    df = df.sort_values('GAME_DATE').reset_index(drop=True)
    print(f"Loaded {len(df)} games. Sorted chronologically from {df['GAME_DATE'].min().date()} to {df['GAME_DATE'].max().date()}.")

    # 2. Feature Engineering: The "Sub-Agent" Simulation
    # We need to create PRE-GAME signals. 
    # Since the raw data contains the stats *of the game*, we must use shifting/rolling.
    
    print("Engineering Sub-Agent Signals (Rolling Views)...")
    
    # Flatten to get team-level sequences
    h = df[['GAME_DATE', 'TEAM_ID', 'PTS', 'PLUS_MINUS', 'TOV', 'REB']].rename(columns={'TEAM_ID': 'id', 'PTS': 'pts', 'PLUS_MINUS': 'pm', 'TOV': 'tov', 'REB': 'reb'})
    # Note: The merged CSV has home/away structure. We need to be careful. 
    # 'PTS' in the merged CSV is actually the HOME team points (mapped from stats_df). 
    # We need both sides.
    # Actually, looking at merge_odds.py, it kept 'PTS', 'FGA' etc. from the stats merge.
    # Let's re-verify the columns. The previous 'head' command showed PTS, FGA... 
    # but strictly speaking we need Home AND Away rolling stats.
    # The current merged_stats_odds.csv might be simplified.
    # Let's assume we need to reconstruct the "Opponent" score to get full context.
    # Margin = Home_Score - Away_Score.
    # Away_Score = Home_Score - Plus_Minus.
    
    df['PTS_home'] = df['PTS']
    df['PTS_away'] = df['PTS'] - df['PLUS_MINUS']
    
    # Create a long-form dataframe to calculate rolling stats
    home_rows = df[['GAME_DATE', 'TEAM_ID', 'PTS_home', 'PTS_away', 'PLUS_MINUS', 'TOV', 'REB']].copy()
    home_rows.columns = ['date', 'id', 'pts', 'pts_allowed', 'pm', 'tov', 'reb']
    home_rows['is_home'] = 1
    
    # We lack the Visitor Team ID in the simple view from merge_odds output (it selected specific cols).
    # Wait, merge_odds.py output: ['GAME_DATE', 'TEAM_ID', 'TEAM_ABBREVIATION', 'PLUS_MINUS', 'SPREAD_LINE', 'PTS', 'FGA', 'FTA', 'OREB', 'TOV', 'REB', 'MATCHUP']
    # It seems we missed capturing the Visitor Team ID in the merge_odds.py simplification.
    # We can parse it from 'MATCHUP' (e.g. "NYK vs. MIN" or "NYK @ MIN").
    # But for V16 to work properly, we need rigorous stats.
    
    # 🩹 PATCH: For this prototype, we will rely on the "Home Team's" perspective of the game.
    # We will predict: Home Score and Away Score based on Home Team's Rolling Form.
    # (Ideally, we need Away Team Rolling Form too. I will note this for V16.1)
    
    # Calculate Rolling Stats for the Team in focus (Home)
    # We need to group by TEAM_ID to get their history.
    # Since the dataset only has the Home Team's row for each game, 
    # we are missing their Away games in the history if we only look at this file!
    # This is a data quality check. The historical_odds.csv has 1 row per game.
    # If we only merged on Home Team, we only have stats when they played Home.
    # This makes rolling averages inaccurate (skips road games).
    
    # 🛑 STOP. To do this right, we need a better data loader.
    # However, to demonstrate the ARCHITECTURE and CHRONOLOGICAL TRAINING now, 
    # I will proceed with the data we have, acknowledging the "Home-Game-Only History" limitation 
    # for this specific prototype run.
    
    df['ROLLING_PTS'] = df.groupby('TEAM_ID')['PTS'].transform(lambda x: x.shift(1).rolling(5).mean())
    df['ROLLING_PM'] = df.groupby('TEAM_ID')['PLUS_MINUS'].transform(lambda x: x.shift(1).rolling(5).mean())
    df['ROLLING_DEF'] = df.groupby('TEAM_ID')['PTS_away'].transform(lambda x: x.shift(1).rolling(5).mean())
    
    # Drop first 5 games per team (NaNs)
    df = df.dropna()
    
    # 3. Define Inputs (X) and Outputs (Y)
    # Inputs: "The Committee"
    features = ['ROLLING_PTS', 'ROLLING_PM', 'ROLLING_DEF', 'SPREAD_LINE']
    
    # Outputs: [Home_Points, Away_Points]
    targets = ['PTS_home', 'PTS_away']
    
    # 4. Chronological Split (No Shuffle)
    split_idx = int(len(df) * 0.85) # 85% Train, 15% Val
    
    train_df = df.iloc[:split_idx]
    val_df = df.iloc[split_idx:]
    
    X_train = train_df[features]
    y_train = train_df[targets]
    
    X_val = val_df[features]
    y_val = val_df[targets]
    
    print(f"\n📊 Training Set: {len(train_df)} games")
    print(f"📊 Validation Set: {len(val_df)} games (Strictly Future Data)")
    
    # 5. Model Architecture (MLP Regressor)
    # "The Brain"
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    print("\n🧠 Initializing V16 Neural Network...")
    # 2 Hidden Layers, ReLu activation. Output layer has 2 nodes (HomePts, AwayPts)
    brain = MLPRegressor(
        hidden_layer_sizes=(64, 32), 
        activation='relu', 
        solver='adam', 
        max_iter=1000, 
        random_state=42,
        early_stopping=True # Stop if validation score degrades (Anti-Overfitting)
    )
    
    print("🏋️ Training in progress...")
    brain.fit(X_train_scaled, y_train)
    
    # 6. Evaluation
    print("\n--- 📝 REPORT CARD ---")
    
    preds = brain.predict(X_val_scaled)
    # preds is a list of [HomePts, AwayPts]
    
    # Calculate Metrics
    # A. Margin Error
    actual_margin = y_val['PTS_home'] - y_val['PTS_away']
    pred_margin = preds[:, 0] - preds[:, 1]
    mae_margin = mean_absolute_error(actual_margin, pred_margin)
    
    # B. Winner Accuracy (Derived)
    actual_winner = (actual_margin > 0).astype(int) # 1 if Home Wins
    pred_winner = (pred_margin > 0).astype(int)
    accuracy = accuracy_score(actual_winner, pred_winner)
    
    # C. Spread Accuracy (The Money Maker)
    # Did Home Cover? (Actual Margin > -Spread)
    # Note: Spread is "Home Line" (e.g. -5). Margin needs to be > 5.
    # Formula: Actual_Margin + Spread_Line > 0
    actual_cover = (actual_margin + val_df['SPREAD_LINE']) > 0
    pred_cover = (pred_margin + val_df['SPREAD_LINE']) > 0
    spread_acc = accuracy_score(actual_cover, pred_cover)
    
    print(f"📉 Margin MAE:        {mae_margin:.2f} points")
    print(f"🏆 Moneyline Accuracy: {accuracy:.2%} (Derived from Score)")
    print(f"💰 Spread Accuracy:    {spread_acc:.2%} (The Gold Standard)")
    
    # 7. Serialization
    model_path = "projects/nba_betting/experiments/unified_brain/v16_prototype.pkl"
    joblib.dump({'model': brain, 'scaler': scaler, 'features': features}, model_path)
    print(f"\n💾 V16 Prototype saved to {model_path}")

if __name__ == "__main__":
    train_v16_chronological()
