import pandas as pd
import numpy as np
import joblib
import os
import datetime
import time
from nba_api.stats.endpoints import leaguegamefinder, scoreboardv2

def kelly_criterion(p, odds):
    if odds <= 1: return 0
    b = odds - 1
    q = 1 - p
    f_star = (b * p - q) / b
    return max(0, f_star)

def run_v17_war_room():
    print(f"--- 🏛️ NBA WAR ROOM: V17 ML SCAN (FEB 6, 2026) ---")
    
    # 1. Load V17 Brain
    v17_path = "projects/nba_betting/experiments/v17_clean_slate/v17_brain.pkl"
    v17_data = joblib.load(v17_path)
    model, scaler, features = v17_data['model'], v17_data['scaler'], v17_data['features']
    
    # 2. Fetch Slate
    today = "2026-02-06"
    print(f"Fetching games for {today}...")
    try:
        sb = scoreboardv2.ScoreboardV2(game_date=today)
        slate = sb.get_data_frames()[0]
    except:
        print("API Error. Using user-provided context.")
        # Manual slate based on bets in WAR_ROOM_STATUS.md
        # MEM@POR, MIA@?, NOP@?, MIL@?, ?@SAC
        return

    if slate.empty:
        print("No games found for today.")
        return
    
    print(f"Slate Matchups: {[f'{r.VISITOR_TEAM_ID} @ {r.HOME_TEAM_ID}' for _, r in slate.iterrows()]}")

    # 3. Fetch Historical for Rolling Stats
    print("Fetching recent team performance...")
    finder = leaguegamefinder.LeagueGameFinder(season_type_nullable='Regular Season', league_id_nullable='00')
    all_games = finder.get_data_frames()[0]
    all_games['GAME_DATE'] = pd.to_datetime(all_games['GAME_DATE'])
    
    def get_team_rolling(team_id):
        team_games = all_games[all_games['TEAM_ID'] == team_id].sort_values('GAME_DATE', ascending=False)
        last_10 = team_games[team_games['GAME_DATE'] < pd.to_datetime(today)].head(10)
        if len(last_10) < 5: 
            print(f"DEBUG: team {team_id} has only {len(last_10)} games.")
            return None
        
        # OFF_EFF calculation
        last_10['OFF_EFF'] = last_10['PTS'] / last_10['FGA']
        
        res = {
            'R_PTS': last_10['PTS'].mean(),
            'R_FGA': last_10['FGA'].mean(),
            'R_FG_PCT': last_10['FG_PCT'].mean(),
            'R_FG3_PCT': last_10['FG3_PCT'].mean(),
            'R_REB': last_10['REB'].mean(),
            'R_AST': last_10['AST'].mean(),
            'R_TOV': last_10['TOV'].mean(),
            'R_PLUS_MINUS': last_10['PLUS_MINUS'].mean(),
            'R_OFF_EFF': last_10['OFF_EFF'].mean()
        }
        
        last_game = team_games[team_games['GAME_DATE'] < pd.to_datetime(today)].iloc[0]
        days_rest = (pd.to_datetime(today) - last_game['GAME_DATE']).days
        res['REST_DAYS'] = min(days_rest, 7)
        res['IS_B2B'] = 1 if days_rest == 1 else 0
        
        # Streak
        streak = 0
        for wl in team_games[team_games['GAME_DATE'] < pd.to_datetime(today)]['WL']:
            if wl == 'W':
                if streak < 0: break
                streak += 1
            else:
                if streak > 0: break
                streak -= 1
        res['STREAK'] = streak
        
        return res

    # 4. Predict
    print(f"Analyzing {len(slate)} games...")
    results = []
    
    # We need odds. Since I can't search, I will use the odds Jord provided in WAR_ROOM_STATUS.md
    # and default others to -3.5 / KNN ML proxy.
    user_odds = {
        'MEM': 3.25, 'POR': 1.35,
        'MIA': 3.05,
        'NOP': 4.75,
        'MIL': 2.10,
        'SAC': 2.40
    }
    
    for _, game in slate.iterrows():
        h_id, a_id = game['HOME_TEAM_ID'], game['VISITOR_TEAM_ID']
        h_abbr = all_games[all_games['TEAM_ID'] == h_id]['TEAM_ABBREVIATION'].iloc[0]
        a_abbr = all_games[all_games['TEAM_ID'] == a_id]['TEAM_ABBREVIATION'].iloc[0]
        
        print(f"DEBUG: Processing {a_abbr} @ {h_abbr}")
        h_roll = get_team_rolling(h_id)
        a_roll = get_team_rolling(a_id)
        
        if not h_roll or not a_roll: continue
        
        # Approximate Spread
        spread = -3.5 # default
        if h_abbr == 'POR' and a_abbr == 'MEM': spread = -7.5
        
        input_row = {'SPREAD_LINE': spread}
        for k,v in h_roll.items(): input_row[f'HOME_{k}'] = v
        for k,v in a_roll.items(): input_row[f'AWAY_{k}'] = v
        
        input_row['DIFF_PTS'] = h_roll['R_PTS'] - a_roll['R_PTS']
        input_row['DIFF_EFF'] = h_roll['R_OFF_EFF'] - a_roll['R_OFF_EFF']
        input_row['DIFF_PM'] = h_roll['R_PLUS_MINUS'] - a_roll['R_PLUS_MINUS']
        input_row['DIFF_REST'] = h_roll['REST_DAYS'] - a_roll['REST_DAYS']
        input_row['DIFF_STREAK'] = h_roll['STREAK'] - a_roll['STREAK']
        
        X = pd.DataFrame([input_row])[features]
        X_scaled = scaler.transform(X)
        pred_margin = model.predict(X_scaled)[0]
        
        # Probability
        p_h = 1 / (1 + np.exp(-0.15 * pred_margin))
        p_a = 1 - p_h
        
        # Odds
        ml_h = user_odds.get(h_abbr, 1.91)
        ml_a = user_odds.get(a_abbr, 1.91)
        
        results.append({
            'matchup': f"{a_abbr} @ {h_abbr}",
            'pred_margin': pred_margin,
            'p_h': p_h, 'p_a': p_a,
            'odds_h': ml_h, 'odds_a': ml_a,
            'h_abbr': h_abbr, 'a_abbr': a_abbr
        })
        print(f"DEBUG: {a_abbr}@{h_abbr} | Pred: {pred_margin:.1f} | P_H: {p_h:.1%} | P_A: {p_a:.1%}")

    # 5. Kelly Allocation
    bankroll = 88.82
    print(f"\n--- 💰 V17 ALLOCATION (1/4 KELLY, 10% CAP) ---")
    
    potential = []
    for r in results:
        # Home Edge
        f_h = kelly_criterion(r['p_h'], r['odds_h']) * 0.25
        if f_h > 0: potential.append({'team': r['h_abbr'], 'p': r['p_h'], 'odds': r['odds_h'], 'f': f_h, 'matchup': r['matchup']})
        # Away Edge
        f_a = kelly_criterion(r['p_a'], r['odds_a']) * 0.25
        if f_a > 0: potential.append({'team': r['a_abbr'], 'p': r['p_a'], 'odds': r['odds_a'], 'f': f_a, 'matchup': r['matchup']})

    if not potential:
        print("No value bets found by V17.")
        return

    total_f = sum(b['f'] for b in potential)
    scale = 0.10 / total_f if total_f > 0.10 else 1.0
    
    print(f"{'TEAM':<5} | {'PROB':<6} | {'ODDS':<6} | {'STAKE':<8} | {'MATCHUP'}")
    print("-" * 50)
    for b in potential:
        stake = bankroll * b['f'] * scale
        if stake < 0.10: continue
        print(f"{b['team']:<5} | {b['p']:<6.1%} | {b['odds']:<6.2f} | ${stake:<7.2f} | {b['matchup']}")

if __name__ == "__main__":
    run_v17_war_room()
