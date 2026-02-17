import time
import pandas as pd
from nba_api.stats.library.parameters import SeasonAll
from nba_api.stats.endpoints import leaguegamefinder

def fetch_nba_history(start_year=2015, end_year=2024):
    print(f"Fetching NBA game history from {start_year} to {end_year}...")
    
    # Get all games
    game_finder = leaguegamefinder.LeagueGameFinder(season_type_nullable='Regular Season', league_id_nullable='00')
    games = game_finder.get_data_frames()[0]
    
    # Filter by date/season to be safe
    games['GAME_DATE'] = pd.to_datetime(games['GAME_DATE'])
    mask = (games['GAME_DATE'].dt.year >= start_year) & (games['GAME_DATE'].dt.year <= end_year)
    df = games.loc[mask].copy()
    
    # Save raw data
    output_path = "projects/nba_betting/data/raw_games_2015_2024.csv"
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} games to {output_path}")
    return df

if __name__ == "__main__":
    # Start with a manageable range for the Pi 4 (last 10 years)
    fetch_nba_history()
