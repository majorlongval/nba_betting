import pandas as pd
import numpy as np
import joblib
import datetime
import os
from nba_api.stats.endpoints import leaguegamefinder, scoreboardv2
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

def predict_v18():
    print("\n--- 🧠 PROJECT MANHATTAN: V18 INFERENCE ---")
    
    # 1. Load Artifacts
    base_dir = "projects/nba_betting/experiments/v17_clean_slate"
    model_path = os.path.join(base_dir, "v18_brain.pkl")
    scaler_path = os.path.join(base_dir, "v18_scaler.pkl")
    
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        print("❌ Critical: Artifacts missing. Run training first.")
        return

    print("Loading model and scaler...")
    model_pack = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    model = model_pack['model']
    feature_cols = model_pack['features']
    print(f"Model expects {len(feature_cols)} features.")

    # 2. Fetch Today's Slate
    # Using specific date 2026-02-07 as per system context or current date
    # In a real run, this would be datetime.now()
    target_date = "2026-02-07" 
    print(f"Fetching slate for: {target_date}")
    
    try:
        sb = scoreboardv2.ScoreboardV2(game_date=target_date)
        slate = sb.get_data_frames()[0]
    except Exception as e:
        print(f"❌ Error fetching scoreboard: {e}")
        return
    
    if len(slate) == 0:
        print("No games found for this date.")
        return

    # 3. Fetch Season Data for Stats
    print("Fetching season game logs...")
    # Get games for 2025-26 season (assuming we are in Feb 2026)
    season = "2025-26" 
    finder = leaguegamefinder.LeagueGameFinder(season_type_nullable='Regular Season', league_id_nullable='00')
    all_games = finder.get_data_frames()[0]
    all_games['GAME_DATE'] = pd.to_datetime(all_games['GAME_DATE'])
    
    # Filter for games BEFORE target date to avoid leakage (though target date games haven't happened usually)
    # But checking if target_date is in future or past. 11:16 EST is morning, games haven't played.
    # Safe to use all games up to yesterday.
    current_date_dt = pd.to_datetime(target_date)
    past_games = all_games[all_games['GAME_DATE'] < current_date_dt].sort_values('GAME_DATE', ascending=False)
    
    print(f"Analyzing {len(past_games)} past games for stats.")

    def get_team_stats(team_id):
        team_games = past_games[past_games['TEAM_ID'] == team_id]
        
        if len(team_games) == 0:
            return None
        
        # Last 10 games
        last_10 = team_games.head(10)
        
        # Streak
        streak = 0
        if len(team_games) > 0:
            first_wl = team_games.iloc[0]['WL']
            for _, g in team_games.iterrows():
                if g['WL'] == first_wl:
                    streak += 1 if first_wl == 'W' else -1
                else:
                    break
                    
        # Rest Days
        last_game_date = team_games.iloc[0]['GAME_DATE']
        days_diff = (current_date_dt - last_game_date).days
        rest_days = max(1, days_diff - 1) # if played yesterday (diff=1), rest=0
        is_b2b = 1 if rest_days == 0 else 0
        
        # Calculate Rolling Stats (mean of last 10)
        # Using basic box score stats available in LeagueGameFinder
        # Need to calculate OFF_EFF: PTS / (FGA + 0.44*FTA + TOV)
        
        # Vectorized calculation for efficiency on the slice
        pts = last_10['PTS'].mean()
        fga = last_10['FGA'].mean()
        # fg_pct = last_10['FG_PCT'].mean() # This is average of averages, acceptable
        # Actually, aggregating attempts then calculating PCT is better, but training likely used mean of logs.
        # "v16_features_train_v2.csv" columns are "HOME_R_FG_PCT". R usually means Rolling mean.
        
        stats = {
            'R_PTS': last_10['PTS'].mean(),
            'R_FGA': last_10['FGA'].mean(),
            'R_FG_PCT': last_10['FG_PCT'].mean(),
            'R_FG3_PCT': last_10['FG3_PCT'].mean(),
            'R_REB': last_10['REB'].mean(),
            'R_AST': last_10['AST'].mean(),
            'R_TOV': last_10['TOV'].mean(),
            'R_PLUS_MINUS': last_10['PLUS_MINUS'].mean(),
            'R_OFF_EFF': (last_10['PTS'] / (last_10['FGA'] + 0.44*last_10['FTA'] + last_10['TOV'])).mean() * 100,
            'REST_DAYS': rest_days,
            'IS_B2B': is_b2b,
            'STREAK': streak
        }
        return stats

    recommendations = []
    
    print("\nProcessing matchups...")
    
    for _, game in slate.iterrows():
        h_id = game['HOME_TEAM_ID']
        a_id = game['VISITOR_TEAM_ID']
        
        # Get Team Names (fallback if API is weird)
        try:
            h_name = past_games[past_games['TEAM_ID'] == h_id]['TEAM_ABBREVIATION'].iloc[0]
            a_name = past_games[past_games['TEAM_ID'] == a_id]['TEAM_ABBREVIATION'].iloc[0]
        except:
            h_name = f"ID_{h_id}"
            a_name = f"ID_{a_id}"

        h_stats = get_team_stats(h_id)
        a_stats = get_team_stats(a_id)
        
        if not h_stats or not a_stats:
            print(f"Skipping {a_name} @ {h_name} (Insufficient data)")
            continue
            
        # Build Feature Vector
        row = {}
        
        # Home Stats
        for k, v in h_stats.items():
            row[f'HOME_{k}'] = v
            
        # Away Stats
        for k, v in a_stats.items():
            row[f'AWAY_{k}'] = v
            
        # Differentials
        row['DIFF_PTS'] = row['HOME_R_PTS'] - row['AWAY_R_PTS']
        # CRITICAL FIX: Training data stored efficiency as decimal (0.12), not percentage (12.0)
        row['DIFF_EFF'] = (row['HOME_R_OFF_EFF'] - row['AWAY_R_OFF_EFF']) / 100.0
        row['DIFF_PM'] = row['HOME_R_PLUS_MINUS'] - row['AWAY_R_PLUS_MINUS']
        row['DIFF_REST'] = row['HOME_REST_DAYS'] - row['AWAY_REST_DAYS']
        row['DIFF_STREAK'] = row['HOME_STREAK'] - row['AWAY_STREAK']
        
        # SPREAD_LINE removed from training
        # row['SPREAD_LINE'] = -1.0 * row['DIFF_PM']
        
        # Create DataFrame for Scaler
        input_df = pd.DataFrame([row])
        
        if h_name == 'OKC':
            print(f"DEBUG OKC Features (Raw): {row}")
            
        # Reorder columns to match training EXACTLY
        try:
            input_ordered = input_df[feature_cols]
        except KeyError as e:
            print(f"Missing columns for {h_name}: {e}")
            continue
            
        # 4. Scale
        X_scaled = scaler.transform(input_ordered)
        
        # 5. Predict
        prob_win = model.predict_proba(X_scaled)[0][1]
        
        recommendations.append({
            'matchup': f"{a_name} @ {h_name}",
            'home_team': h_name,
            'away_team': a_name,
            'home_win_prob': prob_win
        })
        
    # Output
    print("\n" + "="*50)
    print(f"{'MATCHUP':<20} | {'HOME WIN %':<10} | {'VERDICT'}")
    print("-" * 50)
    
    okc_verified = False
    
    for rec in sorted(recommendations, key=lambda x: x['home_win_prob'], reverse=True):
        p = rec['home_win_prob']
        matchup = rec['matchup']
        
        if p > 0.60: verdict = "Likely Win"
        elif p < 0.40: verdict = "Likely Loss"
        else: verdict = "Tossup"
        
        print(f"{matchup:<20} | {p:.1%}     | {verdict}")
        
        # Verification Check
        if rec['home_team'] == 'OKC' and p > 0.60:
            okc_verified = True
        if rec['away_team'] == 'OKC' and p < 0.40: # If OKC is away and Home Win < 40% -> OKC Win > 60%
            okc_verified = True

    print("="*50)
    if okc_verified:
        print("✅ VERIFICATION PASSED: OKC Win Probability > 60%")
    else:
        print("⚠️ VERIFICATION FAILED: OKC Win Probability < 60% (or not playing)")

if __name__ == "__main__":
    predict_v18()
