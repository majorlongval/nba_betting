"""
Calibration Audit: V14 vs V18
Tests model confidence vs actual win rate on the 2023-24 "Vault" season.
Buckets predictions by confidence and reports sample sizes.
"""

import pandas as pd
import numpy as np
import joblib
from collections import defaultdict
from nba_api.stats.endpoints import leaguegamefinder
import warnings
warnings.filterwarnings('ignore')

def load_vault_season():
    """Load 2023-24 season games (never seen during training)."""
    print("📦 Loading 2023-24 Vault Season...")
    finder = leaguegamefinder.LeagueGameFinder(
        season_nullable='2023-24',
        season_type_nullable='Regular Season',
        league_id_nullable='00'
    )
    all_games = finder.get_data_frames()[0]
    all_games['GAME_DATE'] = pd.to_datetime(all_games['GAME_DATE'])
    
    # Build unique games with home/away team IDs
    # Each game appears twice (once per team). Use MATCHUP to identify home/away.
    # MATCHUP format: "TOR @ BOS" or "BOS vs. TOR" (vs. = home)
    
    unique_games = []
    seen_game_ids = set()
    
    for _, row in all_games.iterrows():
        game_id = row['GAME_ID']
        if game_id in seen_game_ids:
            continue
        seen_game_ids.add(game_id)
        
        # Get both teams for this game
        game_rows = all_games[all_games['GAME_ID'] == game_id]
        
        if len(game_rows) != 2:
            continue
        
        # Identify home/away by MATCHUP field
        # If MATCHUP contains "@", this team is away. If "vs.", this team is home.
        team1, team2 = game_rows.iloc[0], game_rows.iloc[1]
        
        if 'vs.' in team1['MATCHUP']:
            home = team1
            away = team2
        else:
            home = team2
            away = team1
        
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
    """Calculate rolling stats for a team up to (but not including) target_date."""
    team_games = all_games[
        (all_games['TEAM_ID'] == team_id) & 
        (all_games['GAME_DATE'] < target_date)
    ].sort_values('GAME_DATE', ascending=False)
    
    if len(team_games) < 5:  # Need minimum history
        return None
    
    last_n = team_games.head(window)
    
    # Streak (cumulative, not binary)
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
    
    # Rolling averages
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
    """Build feature vector for a single game."""
    h_stats = get_rolling_stats(home_id, game_date, all_games)
    a_stats = get_rolling_stats(away_id, game_date, all_games)
    
    if not h_stats or not a_stats:
        return None
    
    row = {}
    
    # Home features
    for k, v in h_stats.items():
        row[f'HOME_{k}'] = v
    
    # Away features
    for k, v in a_stats.items():
        row[f'AWAY_{k}'] = v
    
    # Differentials
    row['DIFF_PTS'] = row['HOME_R_PTS'] - row['AWAY_R_PTS']
    row['DIFF_EFF'] = (row['HOME_R_OFF_EFF'] - row['AWAY_R_OFF_EFF']) / 100.0  # V18 fix
    row['DIFF_PM'] = row['HOME_R_PLUS_MINUS'] - row['AWAY_R_PLUS_MINUS']
    row['DIFF_REST'] = row['HOME_REST_DAYS'] - row['AWAY_REST_DAYS']
    row['DIFF_STREAK'] = row['HOME_STREAK'] - row['AWAY_STREAK']
    
    return row

def predict_with_model(model_path, scaler_path, features_df):
    """Run predictions using a model + scaler."""
    model_pack = joblib.load(model_path)
    model = model_pack['model']
    feature_cols = model_pack['features']
    
    # Reorder to match training
    X = features_df[feature_cols]
    
    if scaler_path:
        scaler = joblib.load(scaler_path)
        X = scaler.transform(X)
    
    probs = model.predict_proba(X)[:, 1]  # Home win probability
    return probs

def calibrate_model(name, model_path, scaler_path, games, all_games):
    """Run calibration audit for a single model."""
    print(f"\n🔬 Calibrating {name}...")
    
    predictions = []
    actuals = []
    
    for idx, game in games.iterrows():
        home_id = game['HOME_TEAM_ID']
        away_id = game['AWAY_TEAM_ID']
        game_date = game['GAME_DATE']
        
        # Build features
        features = build_features(home_id, away_id, game_date, all_games)
        if not features:
            continue
        
        # Get actual outcome (1 if home won, 0 if away won)
        actual = 1 if game['HOME_WL'] == 'W' else 0
        
        # Predict
        features_df = pd.DataFrame([features])
        try:
            prob = predict_with_model(model_path, scaler_path, features_df)[0]
            predictions.append(prob)
            actuals.append(actual)
        except Exception as e:
            continue
    
    print(f"   Processed {len(predictions)} games")
    
    # Bucket by confidence
    buckets = defaultdict(lambda: {'predicted': [], 'actual': []})
    
    for pred, actual in zip(predictions, actuals):
        # Create 5% buckets: 0-50, 50-55, 55-60, etc.
        if pred < 0.50:
            bucket = '0-50%'
        else:
            bucket_start = int(pred * 20) * 5  # Rounds to nearest 5%
            bucket = f'{bucket_start}-{bucket_start + 5}%'
        
        buckets[bucket]['predicted'].append(pred)
        buckets[bucket]['actual'].append(actual)
    
    # Report
    print(f"\n{'Bucket':<15} | {'Avg Pred':<10} | {'Actual Win %':<15} | {'Games':<8} | {'Calibration'}")
    print("-" * 80)
    
    for bucket in sorted(buckets.keys(), key=lambda x: int(x.split('-')[0])):
        preds = buckets[bucket]['predicted']
        acts = buckets[bucket]['actual']
        
        avg_pred = np.mean(preds) * 100
        actual_win_rate = np.mean(acts) * 100
        n_games = len(preds)
        
        # Calibration verdict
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
    
    # Overall accuracy
    correct = sum(1 for p, a in zip(predictions, actuals) if (p > 0.5 and a == 1) or (p <= 0.5 and a == 0))
    accuracy = correct / len(predictions) * 100
    print(f"\n   Overall Accuracy: {accuracy:.1f}% ({correct}/{len(predictions)})")
    
    return predictions, actuals

def main():
    print("=" * 80)
    print("🎯 CALIBRATION AUDIT: V1 vs V18")
    print("=" * 80)
    
    # Load vault season
    all_games, games = load_vault_season()
    
    # V1 Model (Legacy, battle-tested)
    v1_model = "projects/nba_betting/models/moneyline_win_prob_v1.pkl"
    v1_scaler = None  # V1 didn't save scaler (legacy issue)
    
    # V18 Model (Clean, with scaler)
    v18_model = "projects/nba_betting/experiments/v17_clean_slate/v18_brain.pkl"
    v18_scaler = "projects/nba_betting/experiments/v17_clean_slate/v18_scaler.pkl"
    
    # Run calibration
    try:
        v1_preds, v1_actuals = calibrate_model("V1", v1_model, v1_scaler, games, all_games)
    except Exception as e:
        print(f"❌ V1 failed: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        v18_preds, v18_actuals = calibrate_model("V18", v18_model, v18_scaler, games, all_games)
    except Exception as e:
        print(f"❌ V18 failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("✅ Calibration audit complete!")

if __name__ == "__main__":
    main()
