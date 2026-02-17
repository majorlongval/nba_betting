from nba_api.stats.endpoints import scoreboardv2
import datetime

def get_today_games():
    today = "2026-02-02"
    sb = scoreboardv2.ScoreboardV2(game_date=today)
    games = sb.get_data_frames()[0]
    print(games[['GAME_ID', 'HOME_TEAM_ID', 'VISITOR_TEAM_ID']])

if __name__ == "__main__":
    get_today_games()
