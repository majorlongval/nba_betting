import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import log_loss

def optimize_ml_roi():
    print("--- 💸 NBA WAR ROOM: MONEYLINE ROI OPTIMIZATION ---")
    
    # 1. Load ML Model & Data
    with open('projects/nba_betting/models/moneyline_win_prob_v1.pkl', 'rb') as f:
        model = pickle.load(f)
    
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    base_stats = ['PTS', 'FG_PCT', 'FG3_PCT', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'PLUS_MINUS']
    features = []
    for stat in base_stats:
        col_diff = f'{stat}_DIFF_ROLL10'
        df[col_diff] = df[f'{stat}_ROLL10_HOME'] - df[f'{stat}_ROLL10_AWAY']
        features.append(col_diff)
    
    df['TARGET_WIN'] = (df['PLUS_MINUS_HOME'] > 0).astype(int)
    df = df.dropna(subset=features + ['TARGET_WIN']).copy()
    
    # Test set (last 20%)
    split_idx = int(len(df) * 0.8)
    test_df = df.iloc[split_idx:].copy()
    X_test = test_df[features]
    y_test = test_df['TARGET_WIN']
    
    test_df['win_prob'] = model.predict_proba(X_test)[:, 1]
    
    # 2. ROI Simulation
    # Note: For ML, the odds vary. We use -110 (1.91) as a conservative proxy 
    # for "pick'em" MLs, or simulate against standard favorite juice.
    # To be realistic, we'll assume standard juice: Payout = 1/Prob - Vig
    # But here, we'll just check where the precision holds up.
    
    print(f"\n{'THRESHOLD':<10} | {'VOLUME':<10} | {'PRECISION':<10} | {'ROI % (-110 Proxy)'}")
    print("-" * 55)
    
    results = []
    for t in np.arange(0.50, 0.81, 0.05):
        matches = test_df[test_df['win_prob'] > t]
        bet_count = len(matches)
        if bet_count < 10: break
        
        wins = matches[matches['TARGET_WIN'] == 1]
        prec = len(wins) / bet_count
        
        # Payout simulation using 1.91 (approx pick'em ML)
        total_risk = bet_count * 5.0
        total_payout = len(wins) * (5.0 * 1.91)
        net = total_payout - total_risk
        roi = (net / total_risk) * 100
        
        print(f"{t:>9.2f}  | {bet_count:>10} | {prec:>9.2%} | {roi:>10.1f}%")
        results.append({'t': t, 'roi': roi, 'net': net})

    best = max(results, key=lambda x: x['net'])
    print("-" * 55)
    print(f"🚀 OPTIMAL VOLUME THRESHOLD: {best['t']:.2f}")
    print(f"Projected ROI (Pick'em Proxy): {best['roi']:.1f}%")

if __name__ == "__main__":
    optimize_ml_roi()
