import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

def optimize_payout_threshold():
    print("--- 💸 NBA WAR ROOM: REVENUE OPTIMIZATION ENGINE ---")
    
    # 1. Setup Simulation Data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    
    # Same pre-tipoff features as earlier for strict validity
    h = df[['GAME_DATE_home', 'TEAM_ID_home', 'PTS_home', 'FGA_home', 'REB_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id', 'PTS_home': 'pts', 'FGA_home': 'fga', 'REB_home': 'reb'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away', 'PTS_away', 'FGA_away', 'REB_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'PTS_away': 'pts', 'FGA_away': 'fga', 'REB_away': 'reb'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    flat['r_eff'] = (flat.groupby('id')['pts'].transform(lambda x: x.shift(1).rolling(10).mean()) / 
                     flat.groupby('id')['fga'].transform(lambda x: x.shift(1).rolling(10).mean()))
    flat['r_reb'] = flat.groupby('id')['reb'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['rest'] = flat.groupby('id')['date'].diff().dt.days
    flat['is_b2b'] = (flat['rest'] == 1).astype(int)
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    df = df.merge(flat[['date_str', 'id', 'is_b2b', 'r_eff', 'r_reb']], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'is_b2b': 'h_b2b', 'r_eff': 'h_eff', 'r_reb': 'h_reb'})
    df = df.merge(flat[['date_str', 'id', 'is_b2b', 'r_eff', 'r_reb']], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'is_b2b': 'a_b2b', 'r_eff': 'a_eff', 'r_reb': 'a_reb'})
    df['TARGET'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    features = ['h_b2b', 'a_b2b', 'h_eff', 'a_eff', 'h_reb', 'a_reb']
    df = df.dropna(subset=features)
    
    # Train/Test Split
    test_df = df.iloc[-1000:].copy()
    train_df = df.iloc[:-1000]
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[features])
    X_test = scaler.transform(test_df[features])
    nn = MLPClassifier(hidden_layer_sizes=(32, 16, 8), max_iter=1000, random_state=42)
    nn.fit(X_train, train_df['TARGET'])
    
    # Get probabilities
    test_df['win_prob'] = nn.predict_proba(X_test)[:, 1]
    
    # 2. Revenue Optimization Simulation
    # Parameters
    starting_bankroll = 100.0
    odds = 1.91 # Standard -110 spread odds
    
    print(f"\n{'THRESHOLD':<10} | {'BETS':<6} | {'PRECISION':<10} | {'ROI %':<8} | {'EST. REVENUE (per 1000)'}")
    print("-" * 65)
    
    results = []
    for t in np.arange(0.50, 0.71, 0.01):
        # Simulation: Flat bet $5 per game
        matches = test_df[test_df['win_prob'] > t]
        bet_count = len(matches)
        if bet_count == 0: continue
        
        wins = matches[matches['TARGET'] == 1]
        win_count = len(wins)
        precision = win_count / bet_count
        
        total_risk = bet_count * 5.0
        total_payout = win_count * (5.0 * odds)
        net_profit = total_payout - total_risk
        roi = (net_profit / total_risk) * 100 if total_risk > 0 else 0
        
        results.append({'t': t, 'profit': net_profit})
        print(f"{t:>9.0%} | {bet_count:>6} | {precision:>9.2%} | {roi:>7.1f}% | ${net_profit:>10.2f}")

    # 3. Find Global Maximum
    best = max(results, key=lambda x: x['profit'])
    print("-" * 65)
    print(f"🚀 OPTIMAL REVENUE THRESHOLD: {best['t']:.0%}")
    print(f"Estimated Profit per 1000 games: ${best['profit']:.2f}")

if __name__ == "__main__":
    optimize_payout_threshold()
