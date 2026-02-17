from nba_api.stats.endpoints import teamplayerdashboard, leaguegamefinder
import pandas as pd
import time

def get_star_power_fatigue(team_id, team_name):
    print(f"Calculating Star Power Index for {team_name}...")
    
    # 1. Get Top 5 players by minutes for the season
    dashboard = teamplayerdashboard.TeamPlayerDashboard(team_id=team_id, season='2025-26')
    player_stats = dashboard.get_data_frames()[1] # Players season stats
    
    # Filter for players who actually play
    top_5 = player_stats.sort_values('MIN', ascending=False).head(5)
    star_ids = top_5['PLAYER_ID'].tolist()
    star_names = top_5['PLAYER_NAME'].tolist()
    avg_mins = top_5['MIN'].sum()
    
    print(f"Stars identified: {', '.join(star_names)}")

    # 2. Get last 3 games for the team
    finder = leaguegamefinder.LeagueGameFinder(team_id_nullable=team_id, league_id_nullable='00')
    games = finder.get_data_frames()[0]
    last_3_game_ids = games.sort_values('GAME_DATE', ascending=False).head(3)['GAME_ID'].tolist()
    
    # 3. Fetch box scores for those 3 games to get star minutes
    # Note: We'd ideally use a bulk endpoint, but for the Pi, we'll keep it targeted
    from nba_api.stats.endpoints import boxscoretraditionalv3
    
    recent_mins = 0
    for g_id in last_3_game_ids:
        # v3 uses a different format
        box = boxscoretraditionalv3.BoxScoreTraditionalV3(game_id=g_id)
        player_box = box.get_data_frames()[0]
        
        star_box = player_box[player_box['personId'].isin(star_ids)]
        # v3 might have minutes as a number or string
        for m in star_box['minutes']:
            if isinstance(m, str) and ':' in m:
                try:
                    recent_mins += float(m.split(':')[0]) + float(m.split(':')[1])/60
                except: pass
            elif isinstance(m, (int, float)):
                recent_mins += m
        time.sleep(0.5)

    # 4. Calculate Index
    # Expected minutes over 3 games = avg_mins * 3
    expected_3g = avg_mins * 3
    fatigue_index = recent_mins / expected_3g if expected_3g > 0 else 1.0
    
    return {
        'team': team_name,
        'index': round(fatigue_index, 3),
        'stars': star_names,
        'status': 'FATIGUED' if fatigue_index > 1.1 else ('FRESH' if fatigue_index < 0.9 else 'NORMAL')
    }

def get_all_fatigue_reports(matchups):
    results = []
    for team_id, team_name in matchups:
        try:
            results.append(get_star_power_fatigue(team_id, team_name))
            time.sleep(1) # Extra safe for bulk fetching
        except Exception as e:
            print(f"Error for {team_name}: {e}")
    return results

if __name__ == "__main__":
    # 2026 Beta Crew Team IDs
    beta_matchups = [
        (1610612738, "Celtics"),
        (1610612749, "Bucks"),
        (1610612765, "Pistons"),
        (1610612751, "Nets"),
        (1610612760, "Thunder"),
        (1610612743, "Nuggets"),
        (1610612752, "Knicks"),
        (1610612747, "Lakers"),
        (1610612759, "Spurs"),
        (1610612753, "Magic")
    ]
    
    reports = get_all_fatigue_reports(beta_matchups)
    for r in reports:
        print(f"{r['team']}: {r['index']} ({r['status']}) - Stars: {', '.join(r['stars'][:3])}...")
