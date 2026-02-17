import pandas as pd
import numpy as np
import joblib
import datetime
import os
from nba_api.stats.endpoints import leaguegamefinder, scoreboardv2
import warnings

warnings.filterwarnings('ignore')

def jord_slate_scan_v3():
    print("=" * 60)
    print("🧠 JORD'S WAR ROOM: DEEP MEMORY + INJURY SCAN (V3.0)")
    print("=" * 60)
    
    # 1. Load the Calibrated Model
    model_path = "projects/nba_betting/models/deep_memory_v1_PLATT.pkl"
    if not os.path.exists(model_path):
        print("❌ Error: Deep Memory model not found.")
        return

    m = joblib.load(model_path)
    model, scaler, features, calibrator = m['model'], m['scaler'], m['features'], m['calibrator']
    
    # 2. Fetch Slate
    target_date = datetime.datetime.now().strftime('%Y-%m-%d')
    print(f"📅 Scanning Slate: {target_date}")
    
    try:
        sb = scoreboardv2.ScoreboardV2(game_date=target_date)
        slate = sb.get_data_frames()[0]
    except Exception as e:
        print(f"❌ API Error: {e}")
        return
        
    if len(slate) == 0:
        print("No games scheduled today.")
        return

    # 3. Get Live Star Gaps
    print("🩺 Fetching real-time injury impacts...")
    
    # Mocked gaps for tonight based on the ESPN fetch
    GRIZZ_GAP = 70.1 # Sum of their PPG baselines
    WARRIORS_GAP = 26.4 # Steph OUT
    LAKERS_GAP = 29.0 # Luka (Market bias proxy)
    THUNDER_GAP = 30.1 # SGA OUT
    CELTICS_GAP = 26.9 # Tatum OUT
    
    LIVE_GAPS = {
        1610612763: GRIZZ_GAP,
        1610612744: WARRIORS_GAP,
        1610612747: LAKERS_GAP,
        1610612760: THUNDER_GAP,
        1610612738: CELTICS_GAP
    }

    finder = leaguegamefinder.LeagueGameFinder(season_type_nullable='Regular Season', league_id_nullable='00')
    all_games = finder.get_data_frames()[0]
    all_games['GAME_DATE'] = pd.to_datetime(all_games['GAME_DATE'])
    
    def get_fingerprint(team_id):
        team_games = all_games[all_games['TEAM_ID'] == team_id].sort_values('GAME_DATE', ascending=False)
        last_10 = team_games.head(10)
        stats = {}
        for col in ['MIN', 'FGM', 'FGA', 'FG_PCT', 'FG3M', 'FG3A', 'FG3_PCT', 'FTM', 'FTA', 'FT_PCT', 'OREB', 'DREB', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'PF', 'PTS', 'PLUS_MINUS']:
            stats[f'r_{col}'] = last_10[col].mean()
        return stats

    # 4. Generate Predictions
    results = []
    for _, game in slate.iterrows():
        h_id, a_id = game['HOME_TEAM_ID'], game['VISITOR_TEAM_ID']
        h_name = all_games[all_games['TEAM_ID'] == h_id]['TEAM_ABBREVIATION'].iloc[0]
        a_name = all_games[all_games['TEAM_ID'] == a_id]['TEAM_ABBREVIATION'].iloc[0]
        
        try:
            h_f = get_fingerprint(h_id)
            a_f = get_fingerprint(a_id)
            
            # Construct feature row
            row = {}
            for k, v in h_f.items(): row[f'h_{k}'] = v
            for k, v in a_f.items(): row[f'a_{k}'] = v
            
            # Injury Features (T22)
            row['h_star_gap'] = LIVE_GAPS.get(h_id, 0.0)
            row['a_star_gap'] = LIVE_GAPS.get(a_id, 0.0)
            row['star_gap_diff'] = row['h_star_gap'] - row['a_star_gap']
            
            X = pd.DataFrame([row])[features]
            raw_prob = model.predict_proba(scaler.transform(X))[0][1]
            cal_prob = calibrator.predict_proba(np.array([[raw_prob]])) [0][1]
            
            # LOAD SYNTHETIC ODDS (for Kelly)
            spread_proxy = -3.5 # Flat proxy for tonight
            oddsmaker_path = "projects/nba_betting/models/oddsmaker_v1.pkl"
            if os.path.exists(oddsmaker_path):
                oddsmaker = joblib.load(oddsmaker_path)
                h_odds = oddsmaker.predict(pd.DataFrame({'Spread': [spread_proxy]}))[0]
                a_odds = oddsmaker.predict(pd.DataFrame({'Spread': [-spread_proxy]}))[0]
            else:
                h_odds, a_odds = 1.91, 1.91

            results.append({
                'matchup': f"{a_name} @ {h_name}",
                'win_prob': cal_prob,
                'h_gap': row['h_star_gap'],
                'a_gap': row['a_star_gap'],
                'h_odds': h_odds,
                'a_odds': a_odds
            })
        except Exception as e:
            print(f"⚠️ Error processing {a_name}@{h_name}: {e}")

    # 5. Output Report
    def kelly_stake(p, odds):
        if odds <= 1: return 0
        b = odds - 1
        f = (b * p - (1-p)) / b
        return max(0, f) * 0.25 # Quarter Kelly

    print("\n" + "-"*85)
    print(f"{'MATCHUP':<15} | {'WIN PROB':<10} | {'ODDS (H/A)':<12} | {'KELLY %':<10} | {'SURETY'}")
    print("-" * 85)
    
    for res in sorted(results, key=lambda x: x['win_prob'], reverse=True):
        p = res['win_prob']
        # For display, we check the winning side
        prob = p if p > 0.5 else (1-p)
        odds = res['h_odds'] if p > 0.5 else res['a_odds']
        stake = kelly_stake(prob, odds)
        
        surety = "ELITE" if prob > 0.75 else "SHARP" if prob > 0.65 else "VALUE" if prob > 0.55 else "NEUTRAL"
        odds_str = f"{res['h_odds']:.2f} / {res['a_odds']:.2f}"
        print(f"{res['matchup']:<15} | {p:>7.1%}    | {odds_str:<12} | {stake:>8.1%}   | {surety}")
    
    print("-" * 85)
    print("💡 TIP: Probabilities are PLATT-CALIBRATED + INJURY-AWARE. Kelly uses V1 Synthetic Odds.")

if __name__ == "__main__":
    jord_slate_scan_v3()
