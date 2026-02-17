"""
Two-Stage Calibration Pipeline
Stage 1: Train on pre-2022, calibrate on 2022-23 season
Stage 2: Validate calibrated model on 2023-24 season
"""

import pandas as pd
import numpy as np
import joblib
from collections import defaultdict
from nba_api.stats.endpoints import leaguegamefinder
from sklearn.calibration import CalibratedClassifierCV
import warnings
warnings.filterwarnings('ignore')

def load_season_games(season):
    """Load a specific season's games."""
    print(f"📦 Loading {season} season...")
    finder = leaguegamefinder.LeagueGameFinder(
        season_nullable=season,
        season_type_nullable='Regular Season',
        league_id_nullable='00'
    )
    all_games = finder.get_data_frames()[0]
    all_games['GAME_DATE'] = pd.to_datetime(all_games['GAME_DATE'])
    
    # Build unique games
    unique_games = []
    seen_game_ids = set()
    
    for _, row in all_games.iterrows():
        game_id = row['GAME_ID']
        if game_id in seen_game_ids:
            continue
        seen_game_ids.add(game_id)
        
        game_rows = all_games[all_games['GAME_ID'] == game_id]
        if len(game_rows) != 2:
            continue
        
        team1, team2 = game_rows.iloc[0], game_rows.iloc[1]
        
        if 'vs.' in team1['MATCHUP']:
            home, away = team1, team2
        else:
            home, away = team2, team1
        
        unique_games.append({
            'GAME_ID': game_id,
            'GAME_DATE': row['GAME_DATE'],
            'HOME_TEAM_ID': home['TEAM_ID'],
            'AWAY_TEAM_ID': away['TEAM_ID'],
            'HOME_WL': home['WL']
        })
    
    games = pd.DataFrame(unique_games).sort_values('GAME_DATE')
    print(f"   Found {len(games)} unique games")
    return all_games, games

def get_rolling_stats(team_id, target_date, all_games, window=10):
    """Calculate rolling stats for a team up to target_date."""
    team_games = all_games[
        (all_games['TEAM_ID'] == team_id) & 
        (all_games['GAME_DATE'] < target_date)
    ].sort_values('GAME_DATE', ascending=False)
    
    if len(team_games) < 5:
        return None
    
    last_n = team_games.head(window)
    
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
    rest_days = (target_date - last_game_date).days - 1
    rest_days = max(0, rest_days)
    is_b2b = 1 if rest_days == 0 else 0
    
    stats = {
        'R_PTS': last_n['PTS'].mean(),
        'R_FGA': last_n['FGA'].mean(),
        'R_FG_PCT': last_n['FG_PCT'].mean(),
        'R_FG3_PCT': last_n['FG3_PCT'].mean(),
        'R_REB': last_n['REB'].mean(),
        'R_AST': last_n['AST'].mean(),
        'R_TOV': last_n['TOV'].mean(),
        'R_PLUS_MINUS': last_n['PLUS_MINUS'].mean(),
        'R_OFF_EFF': (last_n['PTS'] / (last_n['FGA'] + 0.44*last_n['FTA'] + last_n['TOV'])).mean() * 100,
        'REST_DAYS': rest_days,
        'IS_B2B': is_b2b,
        'STREAK': streak
    }
    return stats

def build_features(home_id, away_id, game_date, all_games):
    """Build feature vector for a game."""
    h_stats = get_rolling_stats(home_id, game_date, all_games)
    a_stats = get_rolling_stats(away_id, game_date, all_games)
    
    if not h_stats or not a_stats:
        return None
    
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
    
    return row

def build_dataset(games, all_games, model, scaler, feature_cols):
    """Build X, y, and raw predictions for a season."""
    X_list = []
    y_list = []
    raw_probs = []
    
    print(f"   Building dataset from {len(games)} games...")
    skipped = 0
    
    for idx, game in games.iterrows():
        if idx % 100 == 0 and idx > 0:
            print(f"      Processed {idx}/{len(games)}...")
        
        features = build_features(game['HOME_TEAM_ID'], game['AWAY_TEAM_ID'],
                                 game['GAME_DATE'], all_games)
        if not features:
            skipped += 1
            continue
        
        actual = 1 if game['HOME_WL'] == 'W' else 0
        
        try:
            features_df = pd.DataFrame([features])
            X = features_df[feature_cols]
            X_scaled = scaler.transform(X)
            
            # Get raw probability from base model
            prob = model.predict_proba(X_scaled)[0][1]
            
            X_list.append(X_scaled[0])
            y_list.append(actual)
            raw_probs.append(prob)
        except:
            skipped += 1
            continue
    
    print(f"   Built dataset: {len(X_list)} samples ({skipped} skipped)")
    return np.array(X_list), np.array(y_list), np.array(raw_probs)

def analyze_calibration(name, predictions, actuals):
    """Print calibration analysis."""
    print(f"\n📊 {name} Calibration:")
    print("=" * 80)
    
    buckets = defaultdict(lambda: {'predicted': [], 'actual': []})
    
    for pred, actual in zip(predictions, actuals):
        if pred < 0.50:
            bucket = '0-50%'
        else:
            bucket_start = int(pred * 20) * 5
            bucket = f'{bucket_start}-{bucket_start + 5}%'
        
        buckets[bucket]['predicted'].append(pred)
        buckets[bucket]['actual'].append(actual)
    
    print(f"{'Bucket':<15} | {'Avg Pred':<10} | {'Actual Win %':<15} | {'Games':<8} | {'Calibration'}")
    print("-" * 80)
    
    for bucket in sorted(buckets.keys(), key=lambda x: int(x.split('-')[0])):
        preds = buckets[bucket]['predicted']
        acts = buckets[bucket]['actual']
        
        avg_pred = np.mean(preds) * 100
        actual_win_rate = np.mean(acts) * 100
        n_games = len(preds)
        
        diff = abs(avg_pred - actual_win_rate)
        if n_games < 10:
            verdict = "❓ Low sample"
        elif diff < 3:
            verdict = "✅ Well-calibrated"
        elif avg_pred > actual_win_rate:
            verdict = "⚠️ Overconfident"
        else:
            verdict = "⚠️ Underconfident"
        
        print(f"{bucket:<15} | {avg_pred:>6.1f}%   | {actual_win_rate:>10.1f}%    | {n_games:<8} | {verdict}")
    
    correct = sum(1 for p, a in zip(predictions, actuals) if (p > 0.5 and a == 1) or (p <= 0.5 and a == 0))
    accuracy = correct / len(predictions) * 100
    
    print(f"\n   Overall Accuracy: {accuracy:.1f}% ({correct}/{len(predictions)})")
    print(f"   Mean Predicted: {np.mean(predictions)*100:.1f}% | Actual Home Win: {np.mean(actuals)*100:.1f}%")

def main():
    print("=" * 80)
    print("🎯 TWO-STAGE CALIBRATION PIPELINE")
    print("=" * 80)
    
    # Load V18 base model
    print("\n🧠 Loading V18 base model...")
    model_pack = joblib.load("projects/nba_betting/experiments/v17_clean_slate/v18_brain.pkl")
    scaler = joblib.load("projects/nba_betting/experiments/v17_clean_slate/v18_scaler.pkl")
    
    base_model = model_pack['model']
    feature_cols = model_pack['features']
    print(f"   Loaded model with {len(feature_cols)} features")
    
    # STAGE 1: Load 2022-23 season for calibration
    print("\n" + "=" * 80)
    print("STAGE 1: CALIBRATION (2022-23 Season)")
    print("=" * 80)
    
    all_games_2022, games_2022 = load_season_games('2022-23')
    X_cal, y_cal, raw_probs_cal = build_dataset(games_2022, all_games_2022, 
                                                  base_model, scaler, feature_cols)
    
    # Show raw performance on calibration set
    analyze_calibration("BEFORE Calibration (2022-23)", raw_probs_cal, y_cal)
    
    # Apply isotonic calibration
    print("\n🔧 Applying Isotonic Calibration...")
    # Use sklearn's calibration directly on raw probabilities
    from sklearn.isotonic import IsotonicRegression
    
    calibrator = IsotonicRegression(out_of_bounds='clip')
    calibrator.fit(raw_probs_cal, y_cal)
    
    # Get calibrated predictions on same set (sanity check)
    cal_probs_on_cal = calibrator.predict(raw_probs_cal)
    analyze_calibration("AFTER Calibration (2022-23)", cal_probs_on_cal, y_cal)
    
    # STAGE 2: Validate on 2023-24 season
    print("\n" + "=" * 80)
    print("STAGE 2: VALIDATION (2023-24 Season)")
    print("=" * 80)
    
    all_games_2023, games_2023 = load_season_games('2023-24')
    X_val, y_val, raw_probs_val = build_dataset(games_2023, all_games_2023,
                                                  base_model, scaler, feature_cols)
    
    # Raw model performance
    analyze_calibration("V18 RAW (2023-24)", raw_probs_val, y_val)
    
    # Calibrated model performance
    cal_probs_val = calibrator.predict(raw_probs_val)
    analyze_calibration("V18 CALIBRATED (2023-24)", cal_probs_val, y_val)
    
    # Final summary
    print("\n" + "=" * 80)
    print("📈 SUMMARY")
    print("=" * 80)
    
    raw_acc = sum(1 for p, a in zip(raw_probs_val, y_val) if (p > 0.5 and a == 1) or (p <= 0.5 and a == 0)) / len(y_val) * 100
    cal_acc = sum(1 for p, a in zip(cal_probs_val, y_val) if (p > 0.5 and a == 1) or (p <= 0.5 and a == 0)) / len(y_val) * 100
    improvement = cal_acc - raw_acc
    
    print(f"Raw V18 Accuracy (2023-24):        {raw_acc:.2f}%")
    print(f"Calibrated V18 Accuracy (2023-24): {cal_acc:.2f}%")
    print(f"Improvement:                       {improvement:+.2f}%")
    
    # Profitability check (need >52.4% to beat -110 juice)
    breakeven = 52.4
    if cal_acc > breakeven:
        print(f"\n✅ PROFITABLE: {cal_acc:.2f}% > {breakeven}% (beats the juice)")
    elif raw_acc < breakeven < cal_acc:
        print(f"\n⚠️ BORDERLINE: {cal_acc:.2f}% near {breakeven}% breakeven")
    else:
        print(f"\n❌ UNPROFITABLE: {cal_acc:.2f}% < {breakeven}% (loses to juice)")
    
    # Save calibrated model
    print("\n💾 Saving calibrated model...")
    output = {
        'calibrator': calibrator,
        'base_model': base_model,
        'scaler': scaler,
        'features': feature_cols,
        'calibration_season': '2022-23',
        'validation_season': '2023-24',
        'validation_accuracy': cal_acc
    }
    
    output_path = "projects/nba_betting/experiments/v17_clean_slate/v18_calibrated.pkl"
    joblib.dump(output, output_path)
    print(f"   Saved to: {output_path}")
    
    print("\n" + "=" * 80)
    print("✅ Two-stage calibration complete!")
    print("=" * 80)

if __name__ == "__main__":
    main()
