import pandas as pd
import numpy as np
import os
import sys

# Add core path for imports
sys.path.append(os.path.join(os.getcwd(), 'projects/nba_betting'))
from core.auditor import BettingAuditor

def run_pace_volatility_audit():
    print("\n--- 🏟️ JORDAN AUDIT: T36 HIGH-PACE VOLATILITY SHIELD ---")
    
    # 1. Load Data
    path = "projects/nba_betting/data/dual_sided_2014_2025.csv"
    df = pd.read_csv(path)
    
    # 2. Calculate Pace
    # Pace ≈ FGA + 0.44 * FTA - OREB + TOV
    df['h_game_pace'] = df['FGA_home'] + 0.44 * df['FTA_home'] - df['OREB_home'] + df['TOV_home']
    df['a_game_pace'] = df['FGA_away'] + 0.44 * df['FTA_away'] - df['OREB_away'] + df['TOV_away']
    df['total_game_pace'] = (df['h_game_pace'] + df['a_game_pace']) / 2
    
    # 3. Setup Auditor
    # We need the full champion feature set
    gap_path = "projects/nba_betting/data/star_gaps_sharps.csv"
    gaps = pd.read_csv(gap_path)
    gaps['match_id'] = gaps['match_id'].astype(str)
    df['GAME_ID'] = df['GAME_ID'].astype(str)
    df = df.merge(gaps[['match_id', 'h_star_gap', 'a_star_gap', 'star_gap_diff']], left_on='GAME_ID', right_on='match_id', how='inner')
    df['WIN_HOME'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE_home'])
    df['SEASON_ID_home'] = df['SEASON_ID_home'].astype(int)
    
    # Days into season
    season_starts = df.groupby('SEASON_ID_home')['GAME_DATE'].transform('min')
    df['days_into_season'] = (df['GAME_DATE'] - season_starts).dt.days

    auditor = BettingAuditor(df, train_seasons=[22014, 22015, 22016, 22017, 22018, 22019, 22020, 22021, 22022], cal_season=22023, test_season=22024)
    
    # Define Features
    feat_df = auditor.df
    base_features = [c for c in feat_df.columns if c.startswith('h_r_') or c.startswith('a_r_')]
    base_features = feat_df[base_features].select_dtypes(include=[np.number]).columns.tolist()
    champion_features = base_features + ['h_star_gap', 'a_star_gap', 'star_gap_diff', 'days_into_season']
    
    # 4. Train Champion
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import RobustScaler
    
    X_train = auditor.train[champion_features]
    y_train = auditor.train['WIN_HOME']
    
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_train)
    
    model = MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=1000, random_state=42, early_stopping=True)
    model.fit(X_scaled, y_train)
    
    # 5. Evaluate Accuracy across Pace Buckets
    X_test = scaler.transform(auditor.test[champion_features])
    probs = model.predict_proba(X_test)[:, 1]
    y_true = auditor.test['WIN_HOME']
    
    test_results = auditor.test.copy()
    test_results['prob'] = probs
    test_results['correct'] = ( (probs > 0.5) == y_true ).astype(int)
    
    # Bucket by Pace
    test_results['pace_bucket'] = pd.qcut(test_results['total_game_pace'], 4, labels=['Slow', 'Normal', 'Fast', 'Track Meet'])
    
    accuracy_report = test_results.groupby('pace_bucket')['correct'].mean()
    
    print("\n--- 🧪 PACE VOLATILITY AUDIT ---")
    print(accuracy_report)
    
    # Check High Confidence (>70%)
    high_conf = test_results[test_results['prob'] > 0.70]
    high_conf_report = high_conf.groupby('pace_bucket')['correct'].mean()
    
    print("\n[ELITE PICKS (>70%) BY PACE BUCKET]")
    print(high_conf_report)
    
    track_meet_acc = accuracy_report['Track Meet']
    slow_acc = accuracy_report['Slow']
    
    if track_meet_acc < (slow_acc - 0.03):
        print("\n✅ CONFIRMED: High-pace games are more volatile. Suggesting 0.5x Staking Multiplier.")
    else:
        print("\n❌ REJECTED: Pace does not significantly impact model accuracy.")

if __name__ == "__main__":
    run_pace_volatility_audit()
