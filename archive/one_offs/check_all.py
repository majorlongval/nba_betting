from nba_api.stats.endpoints import scoreboardv2
sb = scoreboardv2.ScoreboardV2(game_date="2026-02-04")
print(sb.game_header.get_data_frame()[['GAME_ID', 'HOME_TEAM_ID', 'VISITOR_TEAM_ID', 'GAME_STATUS_TEXT']])
print(sb.line_score.get_data_frame()[['TEAM_ABBREVIATION', 'PTS']])
