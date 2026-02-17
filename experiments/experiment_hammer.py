import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score

def evaluate_hammer_reinforcement():
    print("--- 🧠 EXPERIMENT #6: THE HAMMER REINFORCEMENT LOOP ---")
    
    # 1. Load Data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    
    # 2. Honest Feature Engineering (Strictly Prior Data)
    h = df[['GAME_DATE_home', 'TEAM_ID_home', 'PTS_home', 'FGA_home', 'REB_home', 'TOV_home', 'PLUS_MINUS_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id', 'PTS_home': 'pts', 'FGA_home': 'fga', 'REB_home': 'reb', 'TOV_home': 'tov', 'PLUS_MINUS_home': 'margin'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away', 'PTS_away', 'FGA_away', 'REB_away', 'TOV_away', 'PLUS_MINUS_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'PTS_away': 'pts', 'FGA_away': 'fga', 'REB_away': 'reb', 'TOV_away': 'tov', 'PLUS_MINUS_away': 'margin'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    
    # Calculate Specialist Signals (Shifted by 1)
    flat['r_pm'] = flat.groupby('id')['margin'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['r_eff'] = flat.groupby('id')['pts'].transform(lambda x: x.shift(1).rolling(10).mean()) / flat.groupby('id')['fga'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['r_tov'] = flat.groupby('id')['tov'].transform(lambda x: x.shift(1).rolling(10).mean())
    
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    df = df.merge(flat[['date_str', 'id', 'r_pm', 'r_eff', 'r_tov']], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'r_pm': 'h_pm', 'r_eff': 'h_eff', 'r_tov': 'h_tov'})
    df = df.merge(flat[['date_str', 'id', 'r_pm', 'r_eff', 'r_tov']], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'r_pm': 'a_pm', 'r_eff': 'a_eff', 'r_tov': 'a_tov'})
    
    # Target
    df['TARGET'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    features = ['h_pm', 'a_pm', 'h_eff', 'a_eff', 'h_tov', 'a_tov']
    df = df.dropna(subset=features)
    
    # 3. Training & Staking Audit
    train_df = df.iloc[:-1000]
    test_df = df.iloc[-1000:].copy()
    
    rf = RandomForestClassifier(n_estimators=500, max_depth=6, random_state=42)
    rf.fit(train_df[features], train_df['TARGET'])
    test_df['prob'] = rf.predict_proba(test_df[features])[:, 1]
    
    # NEW SIGNAL: Hammer Reinforcement (Consensus check)
    # If Math Edge > 5 and Efficiency > 1.1 and TOV < 12, it's a HAMMER
    test_df['is_hammer'] = ((test_df['h_pm'] - test_df['a_pm'] > 5) & 
                            (test_df['h_eff'] > 1.15) & 
                            (test_df['h_tov'] < 13)).astype(int)
    
    print("\n[A/B Hammer Audit]")
    
    # Case A: Standard selective betting
    std_preds = (test_df['prob'] > 0.60).astype(int)
    std_prec = precision_score(test_df['TARGET'], std_preds)
    std_vol = sum(std_preds)
    
    # Case B: Hammer-Reinforced
    # Boost confidence if the "Hammer" conditions are met
    test_df['hammer_prob'] = test_df['prob']
    test_df.loc[test_df['is_hammer'] == 1, 'hammer_prob'] += 0.05
    
    ham_preds = (test_df['hammer_prob'] > 0.60).astype(int)
    ham_prec = precision_score(test_df['TARGET'], ham_preds)
    ham_vol = sum(ham_preds)
    
    print(f"[STANDARD BRAIN]")
    print(f"- Precision: {std_prec:.2%}")
    print(f"- Volume: {std_vol}/1000")
    
    print(f"\n[HAMMER-REINFORCED BRAIN]")
    print(f"- Precision: {ham_prec:.2%}")
    print(f"- Volume: {ham_vol}/1000")
    
    if ham_prec >= std_prec:
        print("\n✅ SUCCESS: Consensus reinforcement increases volume without crashing precision.")

if __name__ == "__main__":
    evaluate_hammer_reinforcement()
