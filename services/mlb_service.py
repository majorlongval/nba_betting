from pybaseball import schedule_and_record, batting_stats, pitching_stats
import pandas as pd
import numpy as np

class MLBService:
    """
    Service Layer: Handles MLB-specific data (Quant Mode).
    Focuses on Pitcher/Batter matchups and Park Factors.
    """
    def __init__(self):
        pass

    def get_pitcher_stats(self, player_name, season=2024):
        """Fetches advanced metrics for a starting pitcher."""
        try:
            stats = pitching_stats(season)
            match = stats[stats['Name'].str.contains(player_name, na=False)]
            if not match.empty:
                return match.iloc[0].to_dict()
        except:
            return {}

    def get_team_war(self, team_abbrev, season=2024):
        """Calculates total team WAR (Wins Above Replacement)."""
        try:
            batting = batting_stats(season)
            team_war = batting[batting['Team'] == team_abbrev]['WAR'].sum()
            return team_war
        except:
            return 0.0

    def build_testimony(self, home_team, away_team, h_pitcher, a_pitcher):
        """
        Creates the 'Quant Vector' for an MLB matchup.
        Layers: Pitcher Performance + Team WAR + Fatigue.
        """
        vector = {
            'h_pitcher_era': self.get_pitcher_stats(h_pitcher).get('ERA', 4.0),
            'a_pitcher_era': self.get_pitcher_stats(a_pitcher).get('ERA', 4.0),
            'h_team_war': self.get_team_war(home_team),
            'a_team_war': self.get_team_war(away_team),
        }
        return vector
