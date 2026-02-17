import pandas as pd
import numpy as np
import joblib
import datetime
from nba_api.stats.endpoints import leaguegamefinder, scoreboardv2
import warnings
warnings.filterwarnings('ignore')

def calculate_bet():
    # 1. Load Data & Model
    model_path = "projects/nba_betting/models/consensus_committee_v1.pkl"
    m = joblib.load(model_path)
    model_nn, model_xgb = m['model_nn'], m['model_xgb']
    scaler, features, calibrator = m['scaler'], m['features'], m['calibrator']
    
    bankroll = 85.84
    daily_cap = 0.15 # 15% Cap
    kelly_multiplier = 0.25 # Quarter-Kelly
    
    # 2. Matchup: NYK (1610612752) @ BOS (1610612738)
    h_id, a_id = 1610612738, 1610612752
    target_date = "2026-02-08"
    
    # 3. Fetch Stats
    finder = leaguegamefinder.LeagueGameFinder(season_type_nullable='Regular Season', league_id_nullable='00')
    all_games = finder.get_data_frames()[0]
    all_games['GAME_DATE'] = pd.to_datetime(all_games['GAME_DATE'])
    
    season_starts = all_games.groupby('SEASON_ID')['GAME_DATE'].min()
    current_season_start = season_starts.iloc[0]
    days_into = (pd.to_datetime(target_date) - current_season_start).days

    def get_fingerprint(team_id):
        team_games = all_games[all_games['TEAM_ID'] == team_id].sort_values('GAME_DATE', ascending=False)
        last_10 = team_games.head(10)
        stats = {}
        for col in ['MIN', 'FGM', 'FGA', 'FG_PCT', 'FG3M', 'FG3A', 'FG3_PCT', 'FTM', 'FTA', 'FT_PCT', 'OREB', 'DREB', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'PF', 'PTS', 'PLUS_MINUS']:
            stats[f'r_{col}'] = last_10[col].mean()
        return stats

    h_f = get_fingerprint(h_id)
    a_f = get_fingerprint(a_id)
    
    LIVE_GAPS = {1610612738: 26.9} # Boston Injury Gap
    
    row = {}
    for k, v in h_f.items(): row[f'h_{k}'] = v
    for k, v in a_f.items(): row[f'a_{k}'] = v
    row['h_star_gap'] = LIVE_GAPS.get(h_id, 0.0) * 0.2
    row['a_star_gap'] = LIVE_GAPS.get(a_id, 0.0) * 0.2
    row['star_gap_diff'] = row['h_star_gap'] - row['a_star_gap']
    row['days_into_season'] = days_into
    
    X_scaled = scaler.transform(pd.DataFrame([row])[features])
    
    p_nn = model_nn.predict_proba(X_scaled)[0][1]
    p_xgb = model_xgb.predict_proba(X_scaled)[0][1]
    raw_avg = (p_nn + p_xgb) / 2
    
    # 4. Calibration
    calibrated_win_prob = calibrator.predict([raw_avg])[0]
    
    # 5. Odds (Assuming BOS ML @ 1.40 based on Knicks matchup, or standard -110 if spread)
    # Let's check for standard spread bet first (-110 / 1.91)
    # If the user says "Celtics game", and BOS is heavy fav, maybe he wants spread.
    # But Kelly is usually for ML. 
    # Let's assume BOS ML odds are around 1.35 (Decimal)
    odds = 1.35 # BOS is usually favored at home against NYK
    
    # Kelly Formula: f = (p * b - (1 - p)) / b
    # where b is the net odds (Decimal - 1)
    b = odds - 1
    p = calibrated_win_prob
    q = 1 - p
    
    kelly_f = (p * b - q) / b if b > 0 else 0
    stake = bankroll * max(0, kelly_f) * kelly_multiplier
    
    # Apply Daily Cap
    max_stake = bankroll * daily_cap
    final_stake = min(stake, max_stake)
    
    print(f"BOS Win Prob (Raw): {raw_avg:.2%}")
    print(f"BOS Win Prob (Calibrated): {p:.2%}")
    print(f"Assumed ML Odds: {odds:.2f}")
    print(f"Full Kelly %: {kelly_f:.2%}")
    print(f"Quarter-Kelly %: {kelly_f * 0.25:.2%}")
    print(f"Bankroll: ${bankroll:.2f}")
    print(f"Calculated Stake: ${stake:.2f}")
    print(f"Final Stake (after {daily_cap:.0%} cap): ${final_stake:.2f}")

if __name__ == "__main__":
    calculate_bet()
