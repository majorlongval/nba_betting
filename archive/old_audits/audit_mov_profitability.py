import pandas as pd
import numpy as np
import joblib
import sys
import os
from scipy.stats import norm

# Add core path
sys.path.append(os.path.join(os.getcwd(), 'projects/nba_betting'))
from core.auditor import BettingAuditor

def audit_mov_profitability():
    print("--- 💰 AUDITING MOV ENGINE PROFITABILITY (STAGE 3 VAULT) ---")
    
    # 1. Load Model & Data
    path = "projects/nba_betting/models/mov_brain_v1.pkl"
    if not os.path.exists(path):
        print(f"❌ Model not found: {path}")
        return
        
    package = joblib.load(path)
    model = package['model']
    scaler = package['scaler']
    features = package['features']
    sigma = package['sigma'] # 14.54
    
    print(f"   Model expects {len(features)} features.")
    
    # Load Data
    hist_path = "projects/nba_betting/data/dual_sided_2014_2025.csv"
    gap_path = "projects/nba_betting/data/star_gaps_sharps.csv"
    
    df = pd.read_csv(hist_path)
    gaps = pd.read_csv(gap_path)
    gaps['match_id'] = gaps['match_id'].astype(str)
    df['GAME_ID'] = df['GAME_ID'].astype(str)
    df = df.merge(gaps[['match_id', 'h_star_gap', 'a_star_gap', 'star_gap_diff']], 
                 left_on='GAME_ID', right_on='match_id', how='inner')
    
    df['MOV_TARGET'] = df['PTS_home'] - df['PTS_away']
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE_home'])
    df['SEASON_ID_home'] = df['SEASON_ID_home'].astype(int)
    season_starts = df.groupby('SEASON_ID_home')['GAME_DATE'].transform('min')
    df['days_into_season'] = (df['GAME_DATE'] - season_starts).dt.days

    # 2. Get Stage 3 (Vault) Data
    auditor = BettingAuditor(df, train_seasons=[22022], cal_season=22023, test_season=22024)
    test_df = auditor.test.copy()
    
    # Check for missing features (like B2B which T46 was supposed to add)
    # INJECT REST LOGIC HERE
    print("🔄 Injecting Rest Features into Audit...")
    h_sched = df[['GAME_DATE', 'TEAM_ID_home']].rename(columns={'TEAM_ID_home': 'TEAM_ID'})
    a_sched = df[['GAME_DATE', 'TEAM_ID_away']].rename(columns={'TEAM_ID_away': 'TEAM_ID'})
    full_sched = pd.concat([h_sched, a_sched]).sort_values(['TEAM_ID', 'GAME_DATE']).drop_duplicates()
    
    full_sched['prev_game'] = full_sched.groupby('TEAM_ID')['GAME_DATE'].shift(1)
    full_sched['rest_days'] = (full_sched['GAME_DATE'] - full_sched['prev_game']).dt.days - 1
    full_sched['rest_days'] = full_sched['rest_days'].fillna(3).clip(0, 5) # Cap at 5 days
    full_sched['is_b2b'] = (full_sched['rest_days'] == 0).astype(int)
    
    # Merge back
    df = df.merge(full_sched[['GAME_DATE', 'TEAM_ID', 'rest_days', 'is_b2b']], 
                 left_on=['GAME_DATE', 'TEAM_ID_home'], right_on=['GAME_DATE', 'TEAM_ID'], how='left')
    df = df.rename(columns={'rest_days': 'h_rest_days', 'is_b2b': 'h_is_b2b'}).drop(columns=['TEAM_ID'])
    
    df = df.merge(full_sched[['GAME_DATE', 'TEAM_ID', 'rest_days', 'is_b2b']], 
                 left_on=['GAME_DATE', 'TEAM_ID_away'], right_on=['GAME_DATE', 'TEAM_ID'], how='left')
    df = df.rename(columns={'rest_days': 'a_rest_days', 'is_b2b': 'a_is_b2b'}).drop(columns=['TEAM_ID'])
    
    # Re-init auditor with new df
    auditor = BettingAuditor(df, train_seasons=[22022], cal_season=22023, test_season=22024)
    test_df = auditor.test.copy()
    
    missing = [f for f in features if f not in test_df.columns]
    if missing:
        print(f"⚠️ Missing features in test set: {missing}")
        for m in missing:
            test_df[m] = 0 # Safe fallback for audit
    
    print(f"🔍 Auditing {len(test_df)} games from 2024-25 Season...")
    
    # 3. Generate Predictions
    X_test = scaler.transform(test_df[features])
    preds = model.predict(X_test)
    test_df['predicted_mov'] = preds
    
    # 4. Match with Odds
    odds_path = "projects/nba_betting/data/historical_odds.csv"
    if not os.path.exists(odds_path):
        print("❌ Odds file not found.")
        return

    odds = pd.read_csv(odds_path)
    odds['date'] = pd.to_datetime(odds['game_date'])
    
    # Match logic
    test_df['date_norm'] = pd.to_datetime(test_df['GAME_DATE_home'])
    
    # 'line' column is the spread for the favorite. 
    # 'favorite' column tells us who is favored.
    # We need 'home_spread' specifically.
    
    merged = test_df.merge(odds[['date', 'home_team_abbrev', 'line', 'favorite']], 
                           left_on=['date_norm', 'TEAM_ABBREVIATION_home'],
                           right_on=['date', 'home_team_abbrev'],
                           how='inner')
    
    print(f"   Matched {len(merged)} games with Historical Odds.")

    # 5. Calculate ROI Loop
    print(f"\n{'Prob >':<10} | {'Bets':<6} | {'Win %':<8} | {'ROI':<8} | {'Profit ($)'}")
    print("-" * 60)
    
    for threshold in [0.53, 0.55, 0.57, 0.60, 0.65]:
        t_bets = 0
        t_wins = 0
        t_profit = 0.0
        
        for _, row in merged.iterrows():
            # Logic to derive home_spread from 'line' and 'favorite'
            # If favorite == home_team_abbrev, home_spread = line (e.g. -4.5)
            # If favorite != home_team_abbrev, home_spread = -1 * line (e.g. +4.5)
            
            raw_line = row['line'] # e.g. -4.5
            fav = row['favorite']
            home_team = row['home_team_abbrev']
            
            if fav == home_team:
                home_spread = raw_line
            else:
                # Visitor is favorite. Line is for visitor (e.g. -4.5).
                # So Home is +4.5.
                # Usually line is negative for favorite.
                home_spread = -1 * raw_line
            
            line = home_spread
            target_margin = -1 * line 
            
            pred_mu = row['predicted_mov']
            
            # P(MOV > Target) = 1 - CDF(Target, mu, sigma)
            prob_cover = 1 - norm.cdf(target_margin, loc=pred_mu, scale=sigma)
            
            if prob_cover > threshold:
                t_bets += 1
                actual_mov = row['MOV_TARGET']
                
                # Check result
                if actual_mov > target_margin:
                    t_wins += 1
                    t_profit += 0.909 # Win 0.91 units
                elif actual_mov < target_margin:
                    t_profit -= 1.0 # Lose 1 unit
                # Push = 0 change
        
        roi = (t_profit / t_bets * 100) if t_bets > 0 else 0.0
        win_rate = (t_wins / t_bets * 100) if t_bets > 0 else 0.0
        
        print(f"{threshold:>10.2%} | {t_bets:<6} | {win_rate:>7.1f}% | {roi:>7.1f}% | ${t_profit:.2f}")

if __name__ == "__main__":
    audit_mov_profitability()
