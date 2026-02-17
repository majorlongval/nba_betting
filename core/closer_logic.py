import pandas as pd
from nba_api.stats.endpoints import leaguedashteamclutch
import time

def get_closer_stats(team_id, season='2025-26'):
    """
    Fetches clutch stats for a team in the final 5 minutes of games (Score within 5 points).
    """
    try:
        clutch = leaguedashteamclutch.LeagueDashTeamClutch(
            season=season,
            measure_type_detailed_defense='Base',
            season_type_all_star='Regular Season',
            clutch_time='Last 5 Minutes'
        )
        df = clutch.get_data_frames()[0]
        
        team_stats = df[df['TEAM_ID'] == team_id]
        
        if team_stats.empty:
            return {'FT_PCT': 0.75, 'TOV_CLUTCH': 1.0} # Averages
        
        stats = {
            'FT_PCT': team_stats['FT_PCT'].iloc[0],
            'TOV_CLUTCH': team_stats['TOV'].iloc[0] / team_stats['GP'].iloc[0] if team_stats['GP'].iloc[0] > 0 else 1.0
        }
        return stats
    except Exception as e:
        print(f"Error fetching closer stats for {team_id}: {e}")
        return {'FT_PCT': 0.75, 'TOV_CLUTCH': 1.0}

def calculate_closer_score(team_id):
    stats = get_closer_stats(team_id)
    
    # Closer Score Formula (Heuristic):
    # FT% is good (closer to 1.0 is better)
    # TOV_CLUTCH is bad (closer to 0 is better)
    # Assume average TOV_CLUTCH per game is ~0.8-1.2 in clutch
    
    # Normalized FT% (0.70 to 0.90 -> 0 to 1)
    ft_norm = (stats['FT_PCT'] - 0.70) / 0.20
    ft_norm = max(0, min(1, ft_norm))
    
    # Normalized TOV (0.5 to 1.5 -> 1 to 0)
    tov_norm = 1 - (stats['TOV_CLUTCH'] - 0.5) / 1.0
    tov_norm = max(0, min(1, tov_norm))
    
    closer_score = (ft_norm * 0.6) + (tov_norm * 0.4)
    return round(closer_score * 10, 2) # Scale to 0-10

if __name__ == "__main__":
    # Pelicans: 1610612740, Hornets: 1610612766
    pelicans_score = calculate_closer_score(1610612740)
    time.sleep(1)
    hornets_score = calculate_closer_score(1610612766)
    time.sleep(1)
    # Test with Clippers (1610612746) and 76ers (1610612755)
    clippers_score = calculate_closer_score(1610612746)
    time.sleep(1)
    sixers_score = calculate_closer_score(1610612755)
    
    print(f"Pelicans Closer Score: {pelicans_score}")
    print(f"Hornets Closer Score: {hornets_score}")
    print(f"Clippers Closer Score: {clippers_score}")
    print(f"76ers Closer Score: {sixers_score}")
