import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

def simulate_real_bankroll_growth():
    print("--- 🏦 NBA WAR ROOM: REAL BANKROLL GROWTH SIMULATION ---")
    
    # 1. Setup Data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    h = df[['GAME_DATE_home', 'TEAM_ID_home', 'PTS_home', 'FGA_home', 'REB_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id', 'PTS_home': 'pts', 'FGA_home': 'fga', 'REB_home': 'reb'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away', 'PTS_away', 'FGA_away', 'REB_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'PTS_away': 'pts', 'FGA_away': 'fga', 'REB_away': 'reb'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    flat['r_eff'] = (flat.groupby('id')['pts'].transform(lambda x: x.shift(1).rolling(10).mean()) / 
                     flat.groupby('id')['fga'].transform(lambda x: x.shift(1).rolling(10).mean()))
    flat['r_reb'] = flat.groupby('id')['reb'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    df = df.merge(flat[['date_str', 'id', 'r_eff', 'r_reb']], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'r_eff': 'h_eff', 'r_reb': 'h_reb'})
    df = df.merge(flat[['date_str', 'id', 'r_eff', 'r_reb']], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'r_eff': 'a_eff', 'r_reb': 'a_reb'})
    df['TARGET'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    features = ['h_eff', 'a_eff', 'h_reb', 'a_reb']
    df = df.dropna(subset=features)
    
    test_df = df.iloc[-1000:].copy()
    train_df = df.iloc[:-1000]
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[features])
    X_test = scaler.transform(test_df[features])
    nn = MLPClassifier(hidden_layer_sizes=(32, 16, 8), max_iter=1000, random_state=42)
    nn.fit(X_train, train_df['TARGET'])
    test_df['win_prob'] = nn.predict_proba(X_test)[:, 1]
    
    # 2. Compare Strategies
    odds = 1.91
    start_cash = 100.0
    
    # Strategy A: 50% Threshold (Bet 65% of games)
    # Strategy B: 65% Threshold (Bet 33% of games)
    
    for label, threshold, unit in [("AGRESSIVE GRINDER (50%)", 0.50, 5.0), ("SHARP SNIPER (65%)", 0.65, 5.0)]:
        cash = start_cash
        matches = test_df[test_df['win_prob'] > threshold]
        
        for _, game in matches.iterrows():
            # Stop if bankrupt
            if cash < unit: break
            
            cash -= unit # Risk the unit
            if game['TARGET'] == 1:
                cash += (unit * odds)
        
        print(f"\n[{label}]")
        print(f"Total Bets: {len(matches)}")
        print(f"Final Bankroll: ${cash:.2f}")
        print(f"Total Growth: {((cash - start_cash)/start_cash)*100:.1f}%")

if __name__ == "__main__":
    simulate_real_bankroll_growth()
