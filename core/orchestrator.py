import pandas as pd
import numpy as np
import pickle
import os
import json

from scout_scraper import scrape_nba_injuries
from deep_dive_feb2 import analyze_matchup

# --- STAR POWER INDEX (STATIC WEIGHTS) ---
STAR_WEIGHTS = {
    "Kevin Durant": 7.5,
    "Tyrese Haliburton": 8.0,
    "LaMelo Ball": 6.5,
    "James Harden": 5.5,
    "Joel Embiid": 9.0,
    "Dejounte Murray": 4.5,
    "Obi Toppin": 1.5
}

def get_star_adjustment(team_name, injuries_df):
    if injuries_df is None or injuries_df.empty:
        return 0
    team_injuries = injuries_df[
        (injuries_df['TEAM'].str.lower().str.contains(team_name.lower(), na=False)) & 
        (injuries_df['STATUS'].str.contains('OUT', case=False, na=False))
    ]
    total_adj = 0
    for _, row in team_injuries.iterrows():
        for star, weight in STAR_WEIGHTS.items():
            if star.split()[-1].lower() in row['PLAYER'].lower():
                total_adj += weight
    return total_adj

class JarvisNBAOrchestratorV3:
    def __init__(self, bankroll=97.46):
        self.bankroll = bankroll
        # Load the Final Spread Sniper (Pass 6)
        try:
            with open("projects/nba_betting/models/nba_spread_brain_final.pkl", "rb") as f:
                self.brain = pickle.load(f)
        except:
            self.brain = None
        
    def get_neural_confidence(self, game_data):
        if not self.brain: return 0.5
        try:
            X = pd.DataFrame([game_data])[self.brain['features']]
            # Note: RandomForest doesn't strictly need scaling but we keep features aligned
            return self.brain['model'].predict_proba(X)[0][1]
        except:
            return 0.5
        
    def run_full_analysis(self, games):
        print(f"--- 🏛️ JARVIS NBA ORCHESTRATOR V3: {len(games)} MATCHUPS ---")
        from scout_scraper import scrape_nba_injuries
        injuries = scrape_nba_injuries()
            
        reports = []
        for game in games:
            # 1. Specialist A: Math/Quant
            from deep_dive_feb2 import analyze_matchup, get_rolling_stats
            math_report = analyze_matchup(game['h_name'], game['h_id'], game['a_name'], game['a_id'], game['spread'], game['total'])
            h_stats = get_rolling_stats(game['h_name'])
            a_stats = get_rolling_stats(game['a_name'])
            
            # 2. Specialist B: Scout/Stars
            h_star_loss = get_star_adjustment(game['h_name'], injuries)
            a_star_loss = get_star_adjustment(game['a_name'], injuries)
            star_net = a_star_loss - h_star_loss
            
            # 3. THE SPREAD SNIPER (RF)
            # Features: ['line', 'math_edge', 'ft_diff', 'reb_diff', 'pts_diff']
            brain_input = {
                'line': game['spread'],
                'math_edge': math_report['edge_spread'] + star_net,
                'ft_diff': h_stats['FG_PCT'] - a_stats['FG_PCT'], # Proxy for efficiency
                'reb_diff': h_stats['REB'] - a_stats['REB'],
                'pts_diff': h_stats['PTS'] - a_stats['PTS']
            }
            nn_prob = self.get_neural_confidence(brain_input)
            
            # 4. Dynamic Staking (Optimized for Revenue)
            # Threshold > 54% for positive ROI growth
            units = 0
            if nn_prob > 0.54:
                # Scale $2 to $10 based on confidence (bankroll ~100)
                risk_amt = 2.0 + (max(0, nn_prob - 0.54) / 0.1) * 8.0
                risk_amt = min(10.0, risk_amt)
                units = round(risk_amt / (self.bankroll * 0.05), 1) # Units relative to bankroll
            else:
                risk_amt = 0
            
            reports.append({
                'matchup': math_report['matchup'],
                'spread_line': game['spread'],
                'total_edge': brain_input['math_edge'],
                'brain_conf': round(nn_prob, 3),
                'recommendation': f"{units} Units (${round(risk_amt, 2)})" if risk_amt > 0 else "PASS"
            })
            
        return reports

if __name__ == "__main__":
    orch = JarvisNBAOrchestratorV3()
    today_games = [
        {'h_name': 'Clippers', 'h_id': 1610612746, 'a_name': '76ers', 'a_id': 1610612755, 'spread': -2.5, 'total': 221.5},
        {'h_name': 'Grizzlies', 'h_id': 1610612763, 'a_name': 'Timberwolves', 'a_id': 1610612750, 'spread': 7.5, 'total': 229.5},
        {'h_name': 'Pacers', 'h_id': 1610612754, 'a_name': 'Rockets', 'a_id': 1610612745, 'spread': 5.5, 'total': 219.5}
    ]
    final_reports = orch.run_full_analysis(today_games)
    print("\n" + "="*40)
    print(json.dumps(final_reports, indent=2))
