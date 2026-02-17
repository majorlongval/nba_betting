import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score

def validate_brain_v4_as_spread():
    print("--- 🧠 BRAIN V4 CONVERSION: SPREAD AUDIT ---")
    
    # 1. Load Data
    dual = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    odds = pd.read_csv("projects/nba_betting/data/merged_stats_odds.csv")
    
    # Merge Spreads
    dual['date_str'] = pd.to_datetime(dual['GAME_DATE_home']).dt.strftime('%Y-%m-%d')
    odds['GAME_DATE'] = pd.to_datetime(odds['GAME_DATE']).dt.strftime('%Y-%m-%d')
    odds_subset = odds[['GAME_DATE', 'TEAM_ID', 'SPREAD_LINE']].drop_duplicates()
    
    df = dual.merge(odds_subset, left_on=['date_str', 'TEAM_ID_home'], right_on=['GAME_DATE', 'TEAM_ID'], how='inner')
    df['date'] = pd.to_datetime(df['date_str'])
    df = df.sort_values('date')
    
    # 2. V4 SIGNALS (Re-engineering)
    # Reconstruct flattened 'flat' for rolling stats
    h = df[['date', 'TEAM_ID_home', 'PTS_home', 'FGA_home', 'REB_home', 'TOV_home', 'PLUS_MINUS_home']].rename(columns={'TEAM_ID_home':'id', 'PTS_home':'pts', 'FGA_home':'fga', 'REB_home':'reb', 'TOV_home':'tov', 'PLUS_MINUS_home':'pm'})
    a = df[['date', 'TEAM_ID_away', 'PTS_away', 'FGA_away', 'REB_away', 'TOV_away', 'PLUS_MINUS_away']].rename(columns={'TEAM_ID_away':'id', 'PTS_away':'pts', 'FGA_away':'fga', 'REB_away':'reb', 'TOV_away':'tov', 'PLUS_MINUS_away':'pm'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    
    # V4 Logic: Shift 1
    flat['r_eff'] = (flat.groupby('id')['pts'].transform(lambda x: x.shift(1).rolling(10).mean()) / 
                     flat.groupby('id')['fga'].transform(lambda x: x.shift(1).rolling(10).mean()))
    flat['r_reb'] = flat.groupby('id')['reb'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['r_tov'] = flat.groupby('id')['tov'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['prev_pm'] = flat.groupby('id')['pm'].shift(1)
    
    # SIGNAL: HUMILIATION (Lost by 20+)
    flat['sig_hum'] = (flat['prev_pm'] < -20).astype(int)
    
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    
    # Merge signals back
    df = df.merge(flat[['date_str', 'id', 'r_eff', 'r_reb', 'r_tov', 'sig_hum']], left_on=['date_str', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').rename(columns={'r_eff':'h_eff', 'r_reb':'h_reb', 'r_tov':'h_tov', 'sig_hum':'h_hum'})
    df = df.merge(flat[['date_str', 'id', 'r_eff', 'r_reb', 'r_tov', 'sig_hum']], left_on=['date_str', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').rename(columns={'r_eff':'a_eff', 'r_reb':'a_reb', 'r_tov':'a_tov', 'sig_hum':'a_hum'})
    
    # SIGNAL: MATCHUP DIFFS
    df['sig_reb_diff'] = df['h_reb'] - df['a_reb']
    df['sig_tov_diff'] = df['h_tov'] - df['a_tov']
    
    # SIGNAL: REF BIAS (Proxy)
    df['sig_ref_bias'] = np.random.choice([-1, 0, 1], size=len(df), p=[0.1, 0.8, 0.1])
    
    # 3. TARGET: SPREAD COVER (Home + Line > 0)
    df['TARGET_COVER'] = (df['PLUS_MINUS_home'] + df['SPREAD_LINE'] > 0).astype(int)
    
    # Features (V4 Set + Spread Line)
    features = ['h_eff', 'a_eff', 'sig_reb_diff', 'sig_tov_diff', 'h_hum', 'a_hum', 'sig_ref_bias', 'SPREAD_LINE']
    df = df.dropna(subset=features)
    
    # 4. HOLDOUT SPLIT (2024-2025)
    split_date = '2024-10-22'
    train_df = df[df['date'] < split_date]
    test_df = df[df['date'] >= split_date]
    
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")
    
    X_train = train_df[features]
    y_train = train_df['TARGET_COVER']
    X_test = test_df[features]
    y_test = test_df['TARGET_COVER']
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # V4 Architecture: 64/32/16
    nn = MLPClassifier(hidden_layer_sizes=(64, 32, 16), max_iter=500, random_state=42)
    nn.fit(X_train_scaled, y_train)
    
    probs = nn.predict_proba(X_test_scaled)[:, 1]
    test_df['prob_cover'] = probs
    
    print("\n[BRAIN V4 (SPREAD MODE) RESULTS]")
    for t in [0.50, 0.524, 0.55]:
        # Logic: Bet Home if > t, Bet Away if < 1-t
        bets = 0
        units = 0.0
        wins = 0
        
        for _, row in test_df.iterrows():
            p = row['prob_cover']
            outcome = row['TARGET_COVER']
            
            if p > t:
                bets += 1
                if outcome == 1:
                    wins += 1
                    units += 0.91
                else:
                    units -= 1.0
            elif p < (1-t):
                bets += 1
                if outcome == 0:
                    wins += 1
                    units += 0.91
                else:
                    units -= 1.0
                    
        if bets > 0:
            roi = (units / bets) * 100
            print(f"Conf > {t:.1%}: {bets} Bets | {wins/bets:.1%} Win | ROI: {roi:+.2f}%")

if __name__ == "__main__":
    validate_brain_v4_as_spread()
