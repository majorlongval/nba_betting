import pandas as pd
import numpy as np
import pickle

def simulate_1_4_kelly_training_actual():
    print("--- 🔬 WAR ROOM: 1/4 KELLY SIMULATION ON FULL TRAINING DATA ---")
    
    # 1. Load ML Model
    with open('projects/nba_betting/models/moneyline_win_prob_v1.pkl', 'rb') as f:
        model = pickle.load(f)
    
    # 2. Load Pro Dataset (Features)
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['TARGET_WIN'] = (df['PLUS_MINUS_HOME'] > 0).astype(int)
    
    base_stats = ['PTS', 'FG_PCT', 'FG3_PCT', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'PLUS_MINUS']
    features = []
    for stat in base_stats:
        col_diff = f'{stat}_DIFF_ROLL10'
        df[col_diff] = df[f'{stat}_ROLL10_HOME'] - df[f'{stat}_ROLL10_AWAY']
        features.append(col_diff)
    
    df = df.dropna(subset=features + ['TARGET_WIN']).sort_values('GAME_DATE')
    
    # 3. Simulate Predictions
    # Note: This is "In-Sample" performance (what you meant by "in the training data")
    df['win_prob'] = model.predict_proba(df[features])[:, 1]
    
    # 4. Simulation Parameters
    initial_bankroll = 100.0
    bankroll = initial_bankroll
    fractional_kelly = 0.25
    history = []
    
    # Use -150 odds (1.67) as a brutal proxy for heavy favorites
    # and to account for the model winning mostly where it's easy.
    fixed_odds = 1.67
    
    # Group by date for daily allocation
    daily_groups = df.groupby('GAME_DATE')
    
    for date, games in daily_groups:
        for _, game in games.iterrows():
            p = game['win_prob']
            # ONLY BET IF WE HAVE A CLEAR ADVANTAGE (Model Prob > Implied)
            # Implied for -150 is 60%. If p < 65%, no edge.
            if p < 0.65: continue
            
            b = fixed_odds - 1
            q = 1 - p
            f_star = (b * p - q) / b
            
            if f_star > 0:
                # Cap stake at 1% for maximum safety
                stake_pct = min(f_star * fractional_kelly, 0.01)
                stake = bankroll * stake_pct
                
                if game['TARGET_WIN'] == 1:
                    bankroll += stake * (fixed_odds - 1)
                else:
                    bankroll -= stake
        history.append(bankroll)

    print(f"Simulation Period: {df['GAME_DATE'].min()} to {df['GAME_DATE'].max()}")
    print(f"Total Games Analyzed: {len(df)}")
    print(f"Final Bankroll: ${bankroll:,.2f}")
    print(f"Total ROI: {((bankroll - initial_bankroll) / initial_bankroll) * 100:,.1f}%")
    print(f"Max Drawdown: ${min(history):.2f}")

if __name__ == "__main__":
    simulate_1_4_kelly_training_actual()
