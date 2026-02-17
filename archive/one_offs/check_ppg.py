from nba_api.stats.endpoints import leaguedashplayerstats
import pandas as pd

def get_ppg(season='2024-25'):
    ps = leaguedashplayerstats.LeagueDashPlayerStats(season=season)
    df = ps.get_data_frames()[0]
    df['PPG'] = df['PTS'] / df['GP']
    return df[['PLAYER_NAME', 'TEAM_ID', 'PPG']]

if __name__ == "__main__":
    df = get_ppg()
    players = [
        "Tyler Herro", "Terry Rozier", # Heat
        "Anthony Davis", "Trae Young", "D'Angelo Russell", "Jaden Hardy", "Alex Sarr", "Bilal Coulibaly" # Wizards
    ]
    results = df[df['PLAYER_NAME'].isin(players)]
    print(results.to_string())
