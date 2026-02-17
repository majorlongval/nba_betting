import pandas as pd
import numpy as np
import pickle
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score
import os

def build_ultimate_master_brain_v9():
    print("--- 🧠 BUILDING MASTER BRAIN V9: THE UNIFIED ULTIMATE ENGINE ---")
    
    # 1. Load data
    df_raw = pd.read_csv("projects/nba_betting/data/raw_games_2015_2024.csv")
    df_raw['GAME_DATE'] = pd.to_datetime(df_raw['GAME_DATE'])
    df_raw = df_raw.sort_values(['TEAM_ID', 'GAME_DATE'])
    
    # 2. Engineering ALL Signals (Shifted)
    print("Engineering unified signal suite...")
    
    # Foundations (Season-long)
    df_raw['won'] = (df_raw['WL'] == 'W').astype(int)
    df_raw['s_wins'] = df_raw.groupby(['SEASON_ID', 'TEAM_ID'])['won'].transform(lambda x: x.shift(1).cumsum()).fillna(0)
    df_raw['s_gp'] = df_raw.groupby(['SEASON_ID', 'TEAM_ID']).cumcount()
    df_raw['win_pct'] = df_raw['s_wins'] / df_raw['s_gp'].replace(0, 1)
    
    # Specialists (Rolling 10)
    for col in ['PTS', 'REB', 'TOV', 'FG_PCT', 'PLUS_MINUS']:
        df_raw[f'r_{col}'] = df_raw.groupby('TEAM_ID')[col].transform(lambda x: x.shift(1).rolling(10).mean())
    
    # 3. Pairing
    df_raw['is_home'] = df_raw['MATCHUP'].str.contains('vs.')
    home = df_raw[df_raw['is_home']].copy()
    away = df_raw[~df_raw['is_home']].copy()
    merged = home.merge(away, on='GAME_ID', suffixes=('_h', '_a'))
    
    # 4. Market Odds
    hist_odds = pd.read_csv("projects/nba_betting/data/historical_odds.csv")
    hist_odds['GAME_DATE_dt'] = pd.to_datetime(hist_odds['game_date'])
    df = merged.merge(hist_odds[['GAME_DATE_dt', 'home_team_abbrev', 'line']], 
                     left_on=['GAME_DATE_h', 'TEAM_ABBREVIATION_h'], 
                     right_on=['GAME_DATE_dt', 'home_team_abbrev'], 
                     how='inner')
    
    # 5. ML Probability (V1 Style Differentials)
    with open('projects/nba_betting/models/moneyline_win_prob_v1.pkl', 'rb') as f:
        ml_model = pickle.load(f)
    
    # V1 expected features: ['PTS_DIFF_ROLL10', 'FG_PCT_DIFF_ROLL10', ..., 'PLUS_MINUS_DIFF_ROLL10']
    ml_feats_map = {'PTS': 'r_PTS', 'FG_PCT': 'r_FG_PCT', 'REB': 'r_REB', 'TOV': 'r_TOV', 'PLUS_MINUS': 'r_PLUS_MINUS'}
    # Note: ML Brain V1 used 9 features. Let's stick to the 5 strongest for the stack to reduce noise.
    # Re-calculating EXACT V1 features for stacking
    v1_full_list = ['PTS', 'FG_PCT', 'FG3_PCT', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'PLUS_MINUS']
    for f in v1_full_list:
        df[f'{f}_DIFF_ROLL10'] = df.groupby('TEAM_ID_h')[f'{f}_h'].transform(lambda x: x.shift(1).rolling(10).mean()) - \
                                df.groupby('TEAM_ID_a')[f'{f}_a'].transform(lambda x: x.shift(1).rolling(10).mean())
    
    v1_inputs = [f'{f}_DIFF_ROLL10' for f in v1_full_list]
    df = df.dropna(subset=v1_inputs)
    df['ml_prob'] = ml_model.predict_proba(df[v1_inputs])[:, 1]
    
    # 6. Combined Ultimate Feature Set
    df['win_pct_diff'] = df['win_pct_h'] - df['win_pct_a']
    df['eff_diff'] = df['r_FG_PCT_h'] - df['r_FG_PCT_a']
    df['pm_diff_10'] = df['r_PLUS_MINUS_h'] - df['r_PLUS_MINUS_a']
    
    # Target
    df['TARGET'] = (df['PLUS_MINUS_h'] + df['line'] > 0).astype(int)
    
    features = ['line', 'ml_prob', 'win_pct_diff', 'eff_diff', 'pm_diff_10']
    df = df.dropna(subset=features + ['TARGET']).sort_values('GAME_DATE_h')
    
    # 7. Training
    split_idx = int(len(df) * 0.8)
    train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:].copy()
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[features])
    X_test = scaler.transform(test_df[features])
    
    # DNN: 3 Layers
    nn = MLPClassifier(hidden_layer_sizes=(32, 16, 8), max_iter=2000, random_state=42, alpha=0.1)
    nn.fit(X_train, train_df['TARGET'])
    
    # 8. Final Audit
    probs = nn.predict_proba(X_test)[:, 1]
    print(f"\n--- MASTER BRAIN V9: UNIFIED STATS ---")
    print(f"{'THRESHOLD':<10} | {'PRECISION':<15} | {'VOL'}")
    print("-" * 45)
    
    results = []
    for t in [0.55, 0.60, 0.65, 0.70, 0.75]:
        matches = (probs > t)
        if sum(matches) < 5: break
        prec = precision_score(test_df['TARGET'][matches], np.ones(sum(matches)))
        print(f"{t:>9.0%} | {prec:>14.2%} | {sum(matches)}")
        results.append(prec)

    with open("projects/nba_betting/models/master_brain_v9_ultimate.pkl", "wb") as f:
        pickle.dump({'model': nn, 'scaler': scaler, 'features': features, 'version': '9.0'}, f)
    
    print(f"\nBreakthrough Check: V9 Peak Precision is {max(results):.2%}")

if __name__ == "__main__":
    build_ultimate_master_brain_v9()
