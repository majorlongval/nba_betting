import pandas as pd
import numpy as np
import pickle
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, accuracy_score

def validate_holdout_2024():
    print("--- 🧠 HOLDOUT SEASON AUDIT: 2024-2025 SEASON ---")
    
    # 1. Load Data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    
    # 2. Re-engineer Features (Strictly preventing leakage)
    h = df[['GAME_DATE_home', 'TEAM_ID_home', 'PTS_home', 'FGA_home', 'REB_home', 'TOV_home', 'PLUS_MINUS_home']].copy()
    h.columns = ['date', 'id', 'pts', 'fga', 'reb', 'tov', 'pm']
    a = df[['GAME_DATE_away', 'TEAM_ID_away', 'PTS_away', 'FGA_away', 'REB_away', 'TOV_away', 'PLUS_MINUS_away']].copy()
    a.columns = ['date', 'id', 'pts', 'fga', 'reb', 'tov', 'pm']
    
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    
    # SHIFT STATS: Row i can only see data from i-1 backward
    flat['r_eff'] = (flat.groupby('id')['pts'].transform(lambda x: x.shift(1).rolling(10).mean()) / 
                     flat.groupby('id')['fga'].transform(lambda x: x.shift(1).rolling(10).mean()))
    flat['r_reb'] = flat.groupby('id')['reb'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['r_tov'] = flat.groupby('id')['tov'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['rest'] = flat.groupby('id')['date'].diff().dt.days
    flat['is_b2b'] = (flat['rest'] == 1).astype(int)
    
    # HUMILIATION SIGNAL (Lost by 20+ points in previous game)
    flat['prev_pm'] = flat.groupby('id')['pm'].shift(1)
    flat['sig_hum'] = (flat['prev_pm'] < -20).astype(int)
    
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    
    # Merge back to matchups
    df = df.merge(flat[['date_str', 'id', 'is_b2b', 'r_eff', 'r_reb', 'r_tov', 'sig_hum']], 
                  left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left') \
           .rename(columns={'is_b2b': 'h_b2b', 'r_eff': 'h_eff', 'r_reb': 'h_reb', 'r_tov': 'h_tov', 'sig_hum': 'h_hum'}) \
           .drop(columns=['date_str', 'id'])
           
    df = df.merge(flat[['date_str', 'id', 'is_b2b', 'r_eff', 'r_reb', 'r_tov', 'sig_hum']], 
                  left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left') \
           .rename(columns={'is_b2b': 'a_b2b', 'r_eff': 'a_eff', 'r_reb': 'a_reb', 'r_tov': 'a_tov', 'sig_hum': 'a_hum'}) \
           .drop(columns=['date_str', 'id'])
    
    # Feature Engineering
    df['sig_reb_diff'] = df['h_reb'] - df['a_reb']
    df['sig_tov_diff'] = df['h_tov'] - df['a_tov']
    
    # Referee Bias (Random proxy for now, as in V4 script)
    df['sig_ref_bias'] = np.random.choice([-1, 0, 1], size=len(df), p=[0.1, 0.8, 0.1])
    
    df['TARGET'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    
    features = ['h_b2b', 'a_b2b', 'h_eff', 'a_eff', 'h_reb', 'a_reb', 'h_hum', 'a_hum', 'sig_ref_bias']
    df = df.dropna(subset=features)
    
    # 3. STRICT CHRONOLOGICAL SPLIT
    # 2024-2025 Season Start: Oct 22, 2024
    split_date = '2024-10-22'
    
    train_df = df[df['GAME_DATE_home'] < split_date].copy()
    test_df = df[df['GAME_DATE_home'] >= split_date].sort_values('GAME_DATE_home').copy()
    
    print(f"Training on {len(train_df)} games (Pre-{split_date})")
    print(f"Validating on {len(test_df)} games (Post-{split_date} - HOLDOUT)")
    
    X_train = train_df[features]
    y_train = train_df['TARGET']
    X_test = test_df[features]
    y_test = test_df['TARGET']
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 4. Train
    nn = MLPClassifier(hidden_layer_sizes=(64, 32, 16), max_iter=1000, random_state=42)
    nn.fit(X_train_scaled, y_train)
    
    # 5. Validate (Chronological Bankroll Sim)
    probs = nn.predict_proba(X_test_scaled)[:, 1]
    test_df['prob'] = probs
    
    print("\n[Performance on Holdout Season]")
    thresholds = [0.50, 0.53, 0.55, 0.60]
    
    for t in thresholds:
        # Simple betting strategy: Bet HOME if prob > t, Bet AWAY if prob < (1-t)
        # Assuming -110 odds (win $0.91, lose $1.00)
        
        bets = 0
        wins = 0
        units = 0.0
        
        for idx, row in test_df.iterrows():
            prob = row['prob']
            actual = row['TARGET'] # 1 = Home Win
            
            outcome = None
            if prob > t:
                bets += 1
                if actual == 1:
                    wins += 1
                    units += 0.91
                else:
                    units -= 1.00
            elif prob < (1 - t):
                bets += 1
                if actual == 0:
                    wins += 1
                    units += 0.91
                else:
                    units -= 1.00
        
        if bets > 0:
            win_rate = wins / bets
            roi = (units / bets) * 100
            print(f"Threshold {t:.0%}: {bets} Bets | {win_rate:.1%} Win Rate | {units:+.2f} Units | ROI: {roi:+.2f}%")
        else:
            print(f"Threshold {t:.0%}: No Bets Placed")

if __name__ == "__main__":
    validate_holdout_2024()
