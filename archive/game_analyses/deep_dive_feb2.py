import pandas as pd
import numpy as np
from nba_api.stats.endpoints import leaguegamefinder, teamplayerdashboard, boxscoretraditionalv3
import time
import json
import os

def get_rolling_stats(team_name, n=10):
    finder = leaguegamefinder.LeagueGameFinder(season_type_nullable='Regular Season', league_id_nullable='00')
    all_games = finder.get_data_frames()[0]
    team_games = all_games[all_games['TEAM_NAME'].str.contains(team_name, case=False)].copy()
    team_games['GAME_DATE'] = pd.to_datetime(team_games['GAME_DATE'])
    team_games = team_games.sort_values('GAME_DATE', ascending=False).head(n)
    
    stats = {
        'PTS': team_games['PTS'].mean(),
        'PLUS_MINUS': team_games['PLUS_MINUS'].mean(),
        'FG_PCT': team_games['FG_PCT'].mean(),
        'FG3_PCT': team_games['FG3_PCT'].mean(),
        'REB': team_games['REB'].mean(),
        'AST': team_games['AST'].mean(),
        'TOV': team_games['TOV'].mean()
    }
    return stats

def get_fatigue_index(team_id, team_name):
    try:
        # Get Star Players (Top 5 by Season Minutes)
        dash = teamplayerdashboard.TeamPlayerDashboard(team_id=team_id, season='2025-26')
        player_stats = dash.get_data_frames()[1]
        top_5 = player_stats.sort_values('MIN', ascending=False).head(5)
        star_ids = top_5['PLAYER_ID'].tolist()
        # GP might be 0 or small
        gp = top_5['GP'].mean()
        season_avg_min_total = top_5['MIN'].sum() / gp if gp > 0 else 180
        
        # Get Last 3 Games
        finder = leaguegamefinder.LeagueGameFinder(team_id_nullable=team_id, league_id_nullable='00')
        games = finder.get_data_frames()[0].sort_values('GAME_DATE', ascending=False).head(3)
        last_3_ids = games['GAME_ID'].tolist()
        
        recent_min_total = 0
        for g_id in last_3_ids:
            box = boxscoretraditionalv3.BoxScoreTraditionalV3(game_id=g_id)
            player_box = box.get_data_frames()[0]
            star_box = player_box[player_box['personId'].isin(star_ids)]
            for m in star_box['minutes']:
                if isinstance(m, str) and ':' in m:
                    recent_min_total += float(m.split(':')[0]) + float(m.split(':')[1])/60
                elif isinstance(m, (int, float)):
                    recent_min_total += m
            time.sleep(0.6)
            
        expected_3g = season_avg_min_total * 3
        index = recent_min_total / expected_3g if expected_3g > 0 else 1.0
        return round(index, 3)
    except Exception as e:
        return 1.0

def analyze_matchup(h_name, h_id, a_name, a_id, spread, total):
    print(f"Deep Analysis: {a_name} @ {h_name}...")
    h_stats = get_rolling_stats(h_name)
    a_stats = get_rolling_stats(a_name)
    h_fatigue = get_fatigue_index(h_id, h_name)
    a_fatigue = get_fatigue_index(a_id, a_name)
    
    # Heuristic Series 3 Spread Logic
    raw_margin = (h_stats['PLUS_MINUS'] - a_stats['PLUS_MINUS']) + 2.5 # HCA
    
    h_adj = 0
    if h_fatigue > 1.05: h_adj = -((h_fatigue - 1.05) / 0.05) * 1.5
    a_adj = 0
    if a_fatigue > 1.05: a_adj = -((a_fatigue - 1.05) / 0.05) * 1.5
    
    final_pred_margin = raw_margin + h_adj - a_adj
    pred_total = h_stats['PTS'] + a_stats['PTS']
    
    return {
        'matchup': f"{a_name} @ {h_name}",
        'h_fatigue': h_fatigue,
        'a_fatigue': a_fatigue,
        'pred_margin': round(final_pred_margin, 1),
        'pred_total': round(pred_total, 1),
        'edge_spread': round(final_pred_margin + spread, 1),
        'edge_total': round(pred_total - total, 1)
    }

if __name__ == "__main__":
    # Pelicans vs Hornets
    m1 = analyze_matchup("Hornets", 1610612766, "Pelicans", 1610612740, -6.5, 231.5)
    
    # Rockets vs Pacers
    m2 = analyze_matchup("Pacers", 1610612754, "Rockets", 1610612745, 5.5, 219.5)

    # Timberwolves vs Grizzlies
    m3 = analyze_matchup("Grizzlies", 1610612763, "Timberwolves", 1610612750, 7.5, 229.5)
    
    # 76ers vs Clippers
    # ID: 76ers 1610612755, Clippers 1610612746
    m4 = analyze_matchup("Clippers", 1610612746, "76ers", 1610612755, 2.5, 221.5)
    
    print("\n" + "="*30)
    print(json.dumps([m1, m2, m3, m4], indent=2))
