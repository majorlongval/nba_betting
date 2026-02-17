import pandas as pd
import numpy as np
from nba_api.stats.endpoints import leaguegamefinder, scoreboardv2, leaguegamelog
import os

class NBAService:
    """
    Service Layer: Handles all NBA-specific data fetching and feature engineering.
    """
    def __init__(self):
        self.team_ids = {
            'ATL': 1610612737, 'BOS': 1610612738, 'CLE': 1610612739, 'NOP': 1610612740,
            'CHI': 1610612741, 'DAL': 1610612742, 'DEN': 1610612743, 'GSW': 1610612744,
            'HOU': 1610612745, 'LAC': 1610612746, 'LAL': 1610612747, 'MIA': 1610612748,
            'MIL': 1610612749, 'MIN': 1610612750, 'BKN': 1610612751, 'NYK': 1610612752,
            'ORL': 1610612753, 'IND': 1610612754, 'PHI': 1610612755, 'PHX': 1610612756,
            'POR': 1610612757, 'SAC': 1610612758, 'SAS': 1610612759, 'OKC': 1610612760,
            'TOR': 1610612761, 'UTA': 1610612762, 'MEM': 1610612763, 'WAS': 1610612764,
            'DET': 1610612765, 'CHA': 1610612766
        }
        self.team_abbr_map = {v: k for k, v in self.team_ids.items()}
        self._all_games_cache = None

    def _get_all_games(self):
        """Fetches all games for the current season and caches them."""
        if self._all_games_cache is not None:
            return self._all_games_cache
        
        try:
            # Use 2025-26 season based on current date (Feb 2026)
            log = leaguegamelog.LeagueGameLog(season='2025-26', league_id='00')
            df = log.get_data_frames()[0]
            df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
            self._all_games_cache = df
            return df
        except Exception as e:
            print(f"Error fetching league log: {e}")
            return pd.DataFrame()

    def get_slate(self, date):
        """Fetches the game schedule for a specific date."""
        try:
            sb = scoreboardv2.ScoreboardV2(game_date=date)
            return sb.get_data_frames()[0]
        except Exception as e:
            print(f"Error fetching slate: {e}")
            return pd.DataFrame()

    def get_rolling_stats(self, team_id, n_games=10):
        """Fetches and calculates rolling stats for a team using the cached log."""
        all_games = self._get_all_games()
        if all_games.empty:
            # Fallback to API if cache fails
            finder = leaguegamefinder.LeagueGameFinder(team_id_nullable=team_id, season_type_nullable='Regular Season', league_id_nullable='00')
            games = finder.get_data_frames()[0].sort_values('GAME_DATE', ascending=False)
        else:
            games = all_games[all_games['TEAM_ID'] == team_id].sort_values('GAME_DATE', ascending=False)
            
        last_n = games.head(n_games)
        
        stats = {}
        for col in ['MIN', 'FGM', 'FGA', 'FG_PCT', 'FG3M', 'FG3A', 'FG3_PCT', 'FTM', 'FTA', 'FT_PCT', 'OREB', 'DREB', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'PF', 'PTS', 'PLUS_MINUS']:
            if col in last_n.columns:
                stats[f'r_{col}'] = last_n[col].mean()
            else:
                stats[f'r_{col}'] = 0.0
            
        # Add Pace/Possessions Feature
        stats['r_POSS'] = stats['r_FGA'] + (0.44 * stats['r_FTA']) - stats['r_OREB'] + stats['r_TOV']
        
        return stats

    def get_injury_gaps(self):
        """Loads the latest automated injury impact gaps."""
        gap_csv = "projects/nba_betting/data/current_injury_gaps.csv"
        if os.path.exists(gap_csv):
            return pd.read_csv(gap_csv)
        return pd.DataFrame()

    def get_b2b_status(self, team_id, date_str):
        """Checks if a team played the day before date_str using cached log."""
        try:
            target_date = pd.to_datetime(date_str)
            yesterday = (target_date - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
            
            all_games = self._get_all_games()
            if all_games.empty:
                finder = leaguegamefinder.LeagueGameFinder(team_id_nullable=team_id, league_id_nullable='00')
                games = finder.get_data_frames()[0]
                games['GAME_DATE'] = pd.to_datetime(games['GAME_DATE']).dt.strftime('%Y-%m-%d')
            else:
                games = all_games[all_games['TEAM_ID'] == team_id].copy()
                games['GAME_DATE'] = games['GAME_DATE'].dt.strftime('%Y-%m-%d')
            
            played_yesterday = not games[games['GAME_DATE'] == yesterday].empty
            return 1.0 if played_yesterday else 0.0
        except Exception as e:
            print(f"B2B Check Error: {e}")
            return 0.0

    def get_trap_status(self, team_id):
        """Checks if a team is in a 'Trap' spot using cached log."""
        try:
            all_games = self._get_all_games()
            if all_games.empty:
                finder = leaguegamefinder.LeagueGameFinder(team_id_nullable=team_id, season_type_nullable='Regular Season', league_id_nullable='00')
                games = finder.get_data_frames()[0].sort_values('GAME_DATE', ascending=False)
            else:
                games = all_games[all_games['TEAM_ID'] == team_id].sort_values('GAME_DATE', ascending=False)
                
            if games.empty: return 0.0
            last_margin = games.iloc[0]['PLUS_MINUS']
            return 1.0 if last_margin >= 15 else 0.0
        except Exception as e:
            print(f"Trap Check Error: {e}")
            return 0.0

    def get_rest_days(self, team_id, date_str):
        """Calculates the number of rest days since the last game using cached log."""
        try:
            target_date = pd.to_datetime(date_str)
            all_games = self._get_all_games()
            if all_games.empty:
                finder = leaguegamefinder.LeagueGameFinder(team_id_nullable=team_id, league_id_nullable='00')
                games = finder.get_data_frames()[0]
                games['GAME_DATE'] = pd.to_datetime(games['GAME_DATE'])
            else:
                games = all_games[all_games['TEAM_ID'] == team_id].copy()
            
            # Get games before target date
            past_games = games[games['GAME_DATE'] < target_date].sort_values('GAME_DATE', ascending=False)
            if past_games.empty:
                return 3.0 # Default to 3 days if no history
            
            last_game_date = past_games.iloc[0]['GAME_DATE']
            delta = (target_date - last_game_date).days
            return float(delta)
        except Exception as e:
            print(f"Rest Days Error: {e}")
            return 3.0

    def build_matchup_vector(self, home_id, away_id, date_str, days_into_season):
        """Constructs the feature vector for a matchup."""
        h_stats = self.get_rolling_stats(home_id)
        a_stats = self.get_rolling_stats(away_id)
        
        row = {}
        for k, v in h_stats.items(): row[f'h_{k}'] = v
        for k, v in a_stats.items(): row[f'a_{k}'] = v
        
        # B2B Check
        row['h_is_b2b'] = self.get_b2b_status(home_id, date_str)
        row['a_is_b2b'] = self.get_b2b_status(away_id, date_str)
        
        # Injury Logic
        gaps = self.get_injury_gaps()
        # (Simplified gap mapping for now)
        row['h_star_gap'] = 0.0
        row['a_star_gap'] = 0.0
        row['star_gap_diff'] = 0.0
        row['days_into_season'] = days_into_season
        
        return row
