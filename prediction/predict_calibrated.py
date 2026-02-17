"""
V18 Calibrated Predictions for Tonight's Slate
Uses the two-stage calibrated model (58.31% accurate on 2023-24 holdout)
"""

import pandas as pd
import numpy as np
import joblib
import datetime
from nba_api.stats.endpoints import leaguegamefinder, scoreboardv2
import warnings
warnings.filterwarnings('ignore')

def get_team_stats(team_id, target_date, past_games):
    """Calculate rolling stats for a team."""
    team_games = past_games[past_games['TEAM_ID'] == team_id]
    
    if len(team_games) == 0:
        return None
    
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
    
    # Rest days
    last_game_date = team_games.iloc[0]['GAME_DATE']
    days_diff = (target_date - last_game_date).days
    rest_days = max(1, days_diff - 1)
    is_b2b = 1 if rest_days == 0 else 0
    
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

def predict_tonight():
    print("=" * 80)
    print("🎯 V18 CALIBRATED PREDICTIONS - TONIGHT'S SLATE")
    print("=" * 80)
    
    # Load calibrated model
    print("\n🧠 Loading V18 Calibrated Model...")
    cal_pack = joblib.load("projects/nba_betting/experiments/v17_clean_slate/v18_calibrated.pkl")
    
    base_model = cal_pack['base_model']
    scaler = cal_pack['scaler']
    calibrator = cal_pack['calibrator']
    feature_cols = cal_pack['features']
    
    print(f"   Validation Accuracy: {cal_pack['validation_accuracy']:.2f}%")
    print(f"   Calibration: {cal_pack['calibration_season']}")
    print(f"   Validation: {cal_pack['validation_season']}")
    
    # Fetch tonight's slate
    target_date = "2026-02-07"
    print(f"\n📅 Fetching slate for: {target_date}")
    
    try:
        sb = scoreboardv2.ScoreboardV2(game_date=target_date)
        slate = sb.get_data_frames()[0]
    except Exception as e:
        print(f"❌ Error fetching scoreboard: {e}")
        return
    
    if len(slate) == 0:
        print("No games found.")
        return
    
    print(f"   Found {len(slate)} games")
    
    # Fetch season data
    print("\n📊 Fetching season data...")
    season = "2025-26"
    finder = leaguegamefinder.LeagueGameFinder(season_type_nullable='Regular Season', league_id_nullable='00')
    all_games = finder.get_data_frames()[0]
    all_games['GAME_DATE'] = pd.to_datetime(all_games['GAME_DATE'])
    
    current_date_dt = pd.to_datetime(target_date)
    past_games = all_games[all_games['GAME_DATE'] < current_date_dt].sort_values('GAME_DATE', ascending=False)
    
    print(f"   Analyzing {len(past_games)} past games")
    
    # Process matchups
    predictions = []
    
    print("\n🔮 Generating predictions...")
    for _, game in slate.iterrows():
        h_id = game['HOME_TEAM_ID']
        a_id = game['VISITOR_TEAM_ID']
        
        try:
            h_name = past_games[past_games['TEAM_ID'] == h_id]['TEAM_ABBREVIATION'].iloc[0]
            a_name = past_games[past_games['TEAM_ID'] == a_id]['TEAM_ABBREVIATION'].iloc[0]
        except:
            h_name = f"ID_{h_id}"
            a_name = f"ID_{a_id}"
        
        h_stats = get_team_stats(h_id, current_date_dt, past_games)
        a_stats = get_team_stats(a_id, current_date_dt, past_games)
        
        if not h_stats or not a_stats:
            print(f"   Skipping {a_name} @ {h_name} (insufficient data)")
            continue
        
        # Build features
        row = {}
        for k, v in h_stats.items():
            row[f'HOME_{k}'] = v
        for k, v in a_stats.items():
            row[f'AWAY_{k}'] = v
        
        row['DIFF_PTS'] = row['HOME_R_PTS'] - row['AWAY_R_PTS']
        row['DIFF_EFF'] = (row['HOME_R_OFF_EFF'] - row['AWAY_R_OFF_EFF']) / 100.0
        row['DIFF_PM'] = row['HOME_R_PLUS_MINUS'] - row['AWAY_R_PLUS_MINUS']
        row['DIFF_REST'] = row['HOME_REST_DAYS'] - row['AWAY_REST_DAYS']
        row['DIFF_STREAK'] = row['HOME_STREAK'] - row['AWAY_STREAK']
        
        # Predict
        input_df = pd.DataFrame([row])
        try:
            X = input_df[feature_cols]
            X_scaled = scaler.transform(X)
            
            # Get raw probability
            raw_prob = base_model.predict_proba(X_scaled)[0][1]
            
            # Apply calibration
            cal_prob = calibrator.predict([raw_prob])[0]
            
            # Detect extrapolation (calibrator trained on 30-95% range)
            extrapolating = False
            if raw_prob < 0.30 or raw_prob > 0.95:
                extrapolating = True
            
            predictions.append({
                'matchup': f"{a_name} @ {h_name}",
                'home_team': h_name,
                'away_team': a_name,
                'raw_prob': raw_prob,
                'calibrated_prob': cal_prob,
                'diff_pts': row['DIFF_PTS'],
                'diff_eff': row['DIFF_EFF'] * 100,  # Convert back to percentage for display
                'extrapolating': extrapolating
            })
        except Exception as e:
            print(f"   Error on {a_name} @ {h_name}: {e}")
            continue
    
    # Output
    print("\n" + "=" * 80)
    print(f"{'MATCHUP':<20} | {'RAW %':<8} | {'CAL %':<8} | {'VERDICT':<15} | {'EDGE':<20} | {'⚠️'}")
    print("-" * 80)
    
    for rec in sorted(predictions, key=lambda x: x['calibrated_prob'], reverse=True):
        raw = rec['raw_prob']
        cal = rec['calibrated_prob']
        matchup = rec['matchup']
        extrap = rec['extrapolating']
        
        # Verdict based on calibrated probability
        if cal > 0.65:
            verdict = "Strong Home"
        elif cal > 0.55:
            verdict = "Lean Home"
        elif cal < 0.35:
            verdict = "Strong Away"
        elif cal < 0.45:
            verdict = "Lean Away"
        else:
            verdict = "Tossup"
        
        # Show statistical edge
        edge = f"+{rec['diff_pts']:.1f}pts, +{rec['diff_eff']:.1f}eff"
        
        # Warning flag for extrapolation
        warning = "EXTRAP" if extrap else ""
        
        print(f"{matchup:<20} | {raw:>6.1%} | {cal:>6.1%} | {verdict:<15} | {edge:<20} | {warning}")
    
    print("=" * 80)
    print("\n📝 Notes:")
    print("   - RAW %: Uncalibrated model output")
    print("   - CAL %: After isotonic calibration (58.31% accurate on holdout)")
    print("   - Calibration trained on 2022-23, validated on 2023-24")
    print("   - Strong picks (>65% or <35%) have higher confidence")
    print("   - EXTRAP: Calibrator extrapolating outside training range (30-95%)")
    print("             → Treat extreme values (0% or 100%) with caution")

if __name__ == "__main__":
    predict_tonight()
