import pandas as pd
import numpy as np
import joblib
import datetime
from nba_api.stats.endpoints import leaguegamefinder, scoreboardv2
import warnings
warnings.filterwarnings('ignore')

def analyze_screenshot():
    # 1. Setup
    model_path = "projects/nba_betting/models/consensus_committee_v1.pkl"
    m = joblib.load(model_path)
    model_nn, model_xgb = m['model_nn'], m['model_xgb']
    scaler, features, calibrator = m['scaler'], m['features'], m['calibrator']
    
    bankroll = 85.84
    daily_cap = 0.15 # 15% Cap
    kelly_multiplier = 0.25 # Quarter-Kelly
    
    # Mise-o-jeu Odds from screenshot
    odds_map = {
        'NYK@BOS': {'side': 'BOS', 'ml': 1.61, 'spread_line': -5.5, 'spread_odds': 2.10},
        'MIA@WAS': {'side': 'WAS', 'ml': 4.50, 'spread_line': 10.5, 'spread_odds': 1.95},
        'IND@TOR': {'side': 'TOR', 'ml': 1.33, 'spread_line': -8.5, 'spread_odds': 1.87},
        'LAC@MIN': {'side': 'MIN', 'ml': 1.33, 'spread_line': -8.5, 'spread_odds': 1.91}
    }
    
    team_ids = {
        'BOS': 1610612738, 'NYK': 1610612752,
        'WAS': 1610612764, 'MIA': 1610612748,
        'TOR': 1610612761, 'IND': 1610612754,
        'MIN': 1610612750, 'LAC': 1610612746
    }
    
    # 2. Fetch Stats
    finder = leaguegamefinder.LeagueGameFinder(season_type_nullable='Regular Season', league_id_nullable='00')
    all_games = finder.get_data_frames()[0]
    all_games['GAME_DATE'] = pd.to_datetime(all_games['GAME_DATE'])
    
    target_date = "2026-02-08"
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

    LIVE_GAPS = {
        1610612760: 30.1, 1610612738: 26.9, 1610612754: 35.1, 1610612761: 10.0, 1610612746: 50.0
    }

    # 3. Predict
    print("\n--- 🏟️ WAR ROOM: MISE-O-JEU ODDS AUDIT ---")
    print(f"{'GAME':<10} | {'SIDE':<4} | {'ODDS':<5} | {'WIN %':<7} | {'EDGE':<6} | {'STAKE'}")
    print("-" * 55)

    final_results = []
    
    for game_name, info in odds_map.items():
        away_name, home_name = game_name.split('@')
        h_id, a_id = team_ids[home_name], team_ids[away_name]
        
        h_f = get_fingerprint(h_id)
        a_f = get_fingerprint(a_id)
        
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
        
        # Calibrated Win Prob for Home Team
        p_home = calibrator.predict([raw_avg])[0]
        
        # Pick info
        side = info['side']
        pick_prob = p_home if side == home_name else (1 - p_home)
        ml_odds = info['ml']
        
        # Edge calculation
        implied_prob = 1 / ml_odds
        edge = pick_prob - implied_prob
        
        # Kelly
        b = ml_odds - 1
        kelly_f = (pick_prob * b - (1 - pick_prob)) / b if b > 0 else 0
        stake = bankroll * max(0, kelly_f) * kelly_multiplier
        
        print(f"{game_name:<10} | {side:<4} | {ml_odds:<5.2f} | {pick_prob:>6.1%} | {edge:>+5.1%} | ${stake:>5.2f}")
        
        final_results.append({'game': game_name, 'stake': stake})

    print("-" * 55)
    total_requested = sum(r['stake'] for r in final_results)
    print(f"Total Portfolio Stake: ${total_requested:.2f}")
    print(f"Daily 15% Cap Limit:   ${bankroll * 0.15:.2f}")

if __name__ == "__main__":
    analyze_screenshot()
