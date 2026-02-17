from nba_api.stats.endpoints import teamplayerdashboard
import pandas as pd

def check_stars(team_id, team_name):
    dash = teamplayerdashboard.TeamPlayerDashboard(team_id=team_id, season='2025-26')
    player_stats = dash.get_data_frames()[1]
    top_5 = player_stats.sort_values('MIN', ascending=False).head(5)
    print(f"\n{team_name} Stars:")
    print(top_5[['PLAYER_NAME', 'MIN', 'GP']])

if __name__ == "__main__":
    check_stars(1610612740, "Pelicans")
    check_stars(1610612766, "Hornets")
    check_stars(1610612745, "Rockets")
    check_stars(1610612754, "Pacers")
