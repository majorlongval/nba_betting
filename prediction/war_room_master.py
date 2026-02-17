import pandas as pd
import numpy as np
import pickle
import time
import datetime
import os
import joblib
from nba_api.stats.endpoints import leaguegamefinder, scoreboardv2

# --- CONFIGURATION ---
BANKROLL = 88.82 
FRACTIONAL_KELLY = 0.25
RISK_CAP_PCT = 0.10 # 10% Max Daily Risk
MIN_BET = 1.00

# NEW PRODUCTION BRAIN (V17 - Leak Free)
MODEL_PATH = "projects/nba_betting/experiments/v17_clean_slate/v17_brain.pkl"

def get_live_odds():
    """
    Odds extracted from Mise-o-jeu+ Screenshots (Feb 6).
    """
    return {
        'DET': {'spread': 1.5,   'ml_home': 2.00, 'ml_away': 1.87},
        'BOS': {'spread': -6.5,  'ml_home': 1.43, 'ml_away': 3.00},
        'MIN': {'spread': -10.5, 'ml_home': 1.25, 'ml_away': 4.25},
        'MIL': {'spread': 1.5,   'ml_home': 2.00, 'ml_away': 1.87},
        'SAC': {'spread': 3.5,   'ml_home': 2.40, 'ml_away': 1.61},
        'POR': {'spread': -7.5,  'ml_home': 1.38, 'ml_away': 3.15},
    }

def get_team_rolling(all_games, team_id, today_date):
    team_games = all_games[all_games['TEAM_ID'] == team_id].sort_values('GAME_DATE', ascending=False)
    today_dt_naive = today_date.replace(tzinfo=None)
    team_games = team_games[team_games['GAME_DATE'] < today_dt_naive].head(10)
    
    if team_games.empty: return None
    
    last_game = team_games.iloc[0]
    days_rest = (today_dt_naive - last_game['GAME_DATE']).days
    is_humil = 1 if last_game['PLUS_MINUS'] < -20 else 0
    
    # Calculate streak
    streak = 0
    # Simple streak logic: check last game
    if last_game['PLUS_MINUS'] > 0: streak = 1
    else: streak = -1

    return {
        'R_PTS': team_games['PTS'].mean(),
        'R_FGA': team_games['FGA'].mean(),
        'R_FG_PCT': team_games['FG_PCT'].mean(),
        'R_FG3_PCT': team_games['FG3_PCT'].mean(),
        'R_REB': team_games['REB'].mean(),
        'R_AST': team_games['AST'].mean(),
        'R_TOV': team_games['TOV'].mean(),
        'R_PLUS_MINUS': team_games['PLUS_MINUS'].mean(),
        'R_OFF_EFF': (team_games['PTS'].sum() / team_games['FGA'].sum()),
        'REST_DAYS': min(days_rest, 7),
        'IS_B2B': 1 if days_rest == 1 else 0,
        'STREAK': streak,
        'IS_HUMIL': is_humil
    }

def kelly_criterion(p, odds):
    if odds <= 1: return 0
    b = odds - 1
    q = 1 - p
    f_star = (b * p - q) / b
    return max(0, f_star)

def get_theoretical_ml(spread):
    lookup = {0.0: 1.91, 0.5: 1.87, 1.0: 1.83, 1.5: 1.76, 2.0: 1.71, 2.5: 1.67, 3.0: 1.63, 3.5: 1.57, 4.0: 1.53, 4.5: 1.48, 5.0: 1.44, 5.5: 1.40, 6.0: 1.36, 6.5: 1.33, 7.0: 1.30, 7.5: 1.28, 8.0: 1.25, 8.5: 1.22, 9.0: 1.20, 9.5: 1.18, 10.0: 1.16, 11.0: 1.12, 12.0: 1.10, 13.0: 1.08, 14.0: 1.06}
    s = abs(spread)
    key = min(lookup.keys(), key=lambda k: abs(k-s))
    base_ml = lookup[key]
    if spread < 0: return base_ml
    else: return round(1 / (1 - (1/base_ml)), 2)

def run_pipeline():
    print(f"--- 🏛️ NBA WAR ROOM MASTER PIPELINE (V17 UNIFIED) ---")
    today_dt = datetime.datetime.now()
    today_str = today_dt.strftime('%Y-%m-%d')
    
    # 1. Load Model
    print("Loading V17 Brain...")
    m = joblib.load(MODEL_PATH)
    model, scaler, features = m['model'], m['scaler'], m['features']

    # 2. Fetch Data
    sb = scoreboardv2.ScoreboardV2(game_date=today_str)
    slate = sb.get_data_frames()[0]
    if len(slate) == 0:
        print("No games found.")
        return

    finder = leaguegamefinder.LeagueGameFinder(season_type_nullable='Regular Season', league_id_nullable='00')
    all_games = finder.get_data_frames()[0]
    all_games['GAME_DATE'] = pd.to_datetime(all_games['GAME_DATE'])
    live_odds = get_live_odds()
    
    recommendations = []
    
    for _, game in slate.iterrows():
        h_id, a_id = game['HOME_TEAM_ID'], game['VISITOR_TEAM_ID']
        try:
            h_name = all_games[all_games['TEAM_ID'] == h_id]['TEAM_ABBREVIATION'].iloc[0]
            a_name = all_games[all_games['TEAM_ID'] == a_id]['TEAM_ABBREVIATION'].iloc[0]
            
            h = get_team_rolling(all_games, h_id, today_dt)
            a = get_team_rolling(all_games, a_id, today_dt)
            if h is None or a is None: continue

            odds_info = live_odds.get(h_name, {'spread': -3.5, 'ml_home': 1.91, 'ml_away': 1.91})
            line = odds_info['spread']

            # Construct Input
            inp = {
                'SPREAD_LINE': line,
                'HOME_R_PTS': h['R_PTS'], 'HOME_R_FGA': h['R_FGA'], 'HOME_R_FG_PCT': h['R_FG_PCT'], 'HOME_R_FG3_PCT': h['R_FG3_PCT'],
                'HOME_R_REB': h['R_REB'], 'HOME_R_AST': h['R_AST'], 'HOME_R_TOV': h['R_TOV'], 'HOME_R_PLUS_MINUS': h['R_PLUS_MINUS'],
                'HOME_R_OFF_EFF': h['R_OFF_EFF'], 'HOME_REST_DAYS': h['REST_DAYS'], 'HOME_IS_B2B': h['IS_B2B'], 'HOME_STREAK': h['STREAK'],
                'AWAY_R_PTS': a['R_PTS'], 'AWAY_R_FGA': a['R_FGA'], 'AWAY_R_FG_PCT': a['R_FG_PCT'], 'AWAY_R_FG3_PCT': a['R_FG3_PCT'],
                'AWAY_R_REB': a['R_REB'], 'AWAY_R_AST': a['R_AST'], 'AWAY_R_TOV': a['R_TOV'], 'AWAY_R_PLUS_MINUS': a['R_PLUS_MINUS'],
                'AWAY_R_OFF_EFF': a['R_OFF_EFF'], 'AWAY_REST_DAYS': a['REST_DAYS'], 'AWAY_IS_B2B': a['IS_B2B'], 'AWAY_STREAK': a['STREAK'],
                'DIFF_PTS': h['R_PTS'] - a['R_PTS'], 'DIFF_EFF': h['R_OFF_EFF'] - a['R_OFF_EFF'], 'DIFF_PM': h['R_PLUS_MINUS'] - a['R_PLUS_MINUS'],
                'DIFF_REST': h['REST_DAYS'] - a['REST_DAYS'], 'DIFF_STREAK': h['STREAK'] - a['STREAK']
            }
            
            X = scaler.transform(pd.DataFrame([inp])[features])
            pred_margin = model.predict(X)[0]
            
            # 1. SPREAD PROB (Sigmoid proxy)
            cover_margin = pred_margin + line
            p_spread = min(0.5 + (abs(cover_margin)/20.0), 0.75)
            
            # 2. ML PROB
            p_ml_h = 1 / (1 + np.exp(-0.15 * pred_margin))
            
            recommendations.append({
                'matchup': f"{a_name} @ {h_name}",
                'h_name': h_name, 'a_name': a_name,
                'p_spread': p_spread, 'cover_side': 'H' if cover_margin > 0 else 'A',
                'p_ml_h': p_ml_h, 'odds_h': odds_info['ml_home'], 'odds_a': odds_info['ml_away'],
                'line': line
            })
        except: pass

    # 3. Calculate Final Slate
    final_bets = []
    for r in recommendations:
        # Spread Bet
        if r['p_spread'] > 0.5:
            # Check Mise-o-jeu specific payout
            odds = 1.98 if "POR" in r['h_name'] else 1.93 if "SAC" in r['h_name'] else 1.91
            f = kelly_criterion(r['p_spread'], odds) * FRACTIONAL_KELLY
            if f > 0:
                name = f"{r['h_name']} {r['line']}" if r['cover_side'] == 'H' else f"{r['a_name']} +{-r['line']}"
                final_bets.append({'name': name, 'p': r['p_spread'], 'odds': odds, 'f': f})
        
        # ML Bet
        f_h = kelly_criterion(r['p_ml_h'], r['odds_h']) * FRACTIONAL_KELLY
        if f_h > 0: final_bets.append({'name': f"{r['h_name']} ML", 'p': r['p_ml_h'], 'odds': r['odds_h'], 'f': f_h})
        f_a = kelly_criterion(1-r['p_ml_h'], r['odds_a']) * FRACTIONAL_KELLY
        if f_a > 0: final_bets.append({'name': f"{r['a_name']} ML", 'p': 1-r['p_ml_h'], 'odds': r['odds_a'], 'f': f_a})

    # 4. Normalize & Apply Rules
    total_f = sum(b['f'] for b in final_bets)
    scale = RISK_CAP_PCT / total_f if total_f > RISK_CAP_PCT else 1.0
    
    print("\n" + "="*85)
    print(f"{'BET':<15} | {'PROB':>6} | {'ODDS':>6} | {'STAKE':>8} | {'EDGE':>6} | {'STATUS'}")
    print("-" * 85)
    
    for b in final_bets:
        stake = BANKROLL * b['f'] * scale
        edge = (b['p'] * b['odds']) - 1
        
        # Fool's Gold Filter
        theory_ml = get_theoretical_ml(10.5) # Generic check
        is_fools_gold = (b['odds'] > theory_ml * 1.10) if b['p'] < 0.40 else False
        
        status = "OK"
        if stake < MIN_BET: status = "SKIP (Small)"
        if is_fools_gold: status = "REJECT (Trap)"
        
        if status == "OK":
            print(f"{b['name']:<15} | {b['p']:>5.1%} | {b['odds']:>5.2f} | ${stake:>7.2f} | {edge:>+5.1%} | {status}")
    print("="*85)

if __name__ == "__main__":
    run_pipeline()
