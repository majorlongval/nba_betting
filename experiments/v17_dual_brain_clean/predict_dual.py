import pandas as pd
import numpy as np
import joblib
import datetime
from nba_api.stats.endpoints import leaguegamefinder, scoreboardv2
import time

def predict_dual_tonight():
    print("--- 🏛️ NBA WAR ROOM: TONIGHT'S DUAL BRAIN PREDICTIONS (CLEAN) ---")
    
    # 1. Load Models
    ml_pack = joblib.load('projects/nba_betting/experiments/v17_dual_brain_clean/model_ml_clean.pkl')
    spread_pack = joblib.load('projects/nba_betting/experiments/v17_dual_brain_clean/model_spread_clean.pkl')
    
    model_ml = ml_pack['model']
    model_spread = spread_pack['model']
    required_features = ml_pack['features']  # Assuming both use same features as per training script
    
    # 2. Fetch Slate
    today = datetime.datetime.now().strftime('%Y-%m-%d')
    print(f"Fetching slate for: {today}")
    sb = scoreboardv2.ScoreboardV2(game_date=today)
    slate = sb.get_data_frames()[0]
    
    if len(slate) == 0:
        print("No games found for today.")
        return

    # 3. Build Features (Must match training exactly)
    finder = leaguegamefinder.LeagueGameFinder(season_type_nullable='Regular Season', league_id_nullable='00')
    all_games = finder.get_data_frames()[0]
    all_games['GAME_DATE'] = pd.to_datetime(all_games['GAME_DATE'])
    
    def get_team_rolling_stats(team_id):
        # Using 10-game window
        games = all_games[all_games['TEAM_ID'] == team_id].sort_values('GAME_DATE', ascending=False)
        last_10 = games.head(10)
        
        # Calculate Streak (Cumulative)
        # Iterate backwards from most recent game until result flips
        streak = 0
        if len(games) > 0:
            first_wl = games.iloc[0]['WL'] # W or L
            for _, g in games.iterrows():
                if g['WL'] == first_wl:
                    streak += 1 if first_wl == 'W' else -1
                else:
                    break
        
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
            'STREAK_VAL': streak
        }
        return stats

    recommendations = []
    
    print(f"\nProcessing {len(slate)} games...")
    
    for _, game in slate.iterrows():
        h_id, a_id = game['HOME_TEAM_ID'], game['VISITOR_TEAM_ID']
        
        try:
            h_name = all_games[all_games['TEAM_ID'] == h_id]['TEAM_ABBREVIATION'].iloc[0]
            a_name = all_games[all_games['TEAM_ID'] == a_id]['TEAM_ABBREVIATION'].iloc[0]
        except:
            h_name, a_name = "HOME", "AWAY"

        try:
            h_stats = get_team_rolling_stats(h_id)
            a_stats = get_team_rolling_stats(a_id)
            
            row = {}
            
            # 1. Rolling Stats
            for k, v in h_stats.items(): 
                if k != 'STREAK_VAL': row[f'HOME_{k}'] = v
            for k, v in a_stats.items(): 
                if k != 'STREAK_VAL': row[f'AWAY_{k}'] = v
            
            # 2. Context Features
            # Approximating spreads based on PM diff to give model a clue
            # If Home PM is +5 and Away PM is -5, diff is +10. Spread ~ -5.
            # V1 suggested checking mean. Usually Favorite is Negative (-5.0).
            # But training might have flipped it. We will use 0.0 for now to be neutral,
            # BUT we fix the Streak which was the biggest smoking gun.
            
            row['SPREAD_LINE'] = 0.0 
            row['HOME_REST_DAYS'] = 1 
            row['AWAY_REST_DAYS'] = 1
            row['HOME_IS_B2B'] = 0
            row['AWAY_IS_B2B'] = 0
            row['HOME_STREAK'] = h_stats['STREAK_VAL']
            row['AWAY_STREAK'] = a_stats['STREAK_VAL']
            
            # 3. Calculate Differentials
            row['DIFF_PTS'] = row['HOME_R_PTS'] - row['AWAY_R_PTS']
            row['DIFF_EFF'] = row['HOME_R_OFF_EFF'] - row['AWAY_R_OFF_EFF']
            row['DIFF_PM'] = row['HOME_R_PLUS_MINUS'] - row['AWAY_R_PLUS_MINUS']
            row['DIFF_REST'] = row['HOME_REST_DAYS'] - row['AWAY_REST_DAYS']
            row['DIFF_STREAK'] = row['HOME_STREAK'] - row['AWAY_STREAK']

            input_df = pd.DataFrame([row])
            
            # Align columns
            for col in required_features:
                if col not in input_df.columns:
                    input_df[col] = 0.0 
            
            X = input_df[required_features]
            
            # Predict
            prob_ml_home = model_ml.predict_proba(X)[0][1]
            prob_cover_home = model_spread.predict_proba(X)[0][1]
            
            recommendations.append({
                'matchup': f"{a_name} @ {h_name}",
                'home_win_prob': prob_ml_home,
                'home_cover_prob': prob_cover_home
            })
            
        except Exception as e:
            print(f"Skipping {a_name} @ {h_name}: {e}")
            
    # Output Table
    print("\n" + "="*65)
    print(f"{'MATCHUP':<15} | {'HOME WIN %':<12} | {'HOME COVER %':<12} | {'VERDICT'}")
    print("-" * 65)
    
    for rec in sorted(recommendations, key=lambda x: x['home_win_prob'], reverse=True):
        p_win = rec['home_win_prob']
        p_cover = rec['home_cover_prob']
        
        # Simple Logic
        if p_win > 0.65: verdict = "STRONG HOME ML"
        elif p_win < 0.35: verdict = "STRONG AWAY ML"
        elif p_cover > 0.55: verdict = "LEAN HOME SPREAD"
        elif p_cover < 0.45: verdict = "LEAN AWAY SPREAD"
        else: verdict = "STAY AWAY"
        
        print(f"{rec['matchup']:<15} | {p_win:<12.3f} | {p_cover:<12.3f} | {verdict}")

if __name__ == "__main__":
    predict_dual_tonight()
