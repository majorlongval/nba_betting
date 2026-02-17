"""
Base class for feature sub-agents.

Each sub-agent is a module that computes features from game data.
Sub-agents must not look at the current game's outcome — all features
must use .shift(1) or equivalent to prevent leakage.
"""
from abc import ABC, abstractmethod
import pandas as pd


class SubAgent(ABC):
    """Base class for all feature sub-agents."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique name for this sub-agent (used in feature prefixes)."""
        ...

    @abstractmethod
    def compute_features(
        self,
        games: pd.DataFrame,
        team_log: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Compute features for each game.

        Args:
            games: One row per game (home perspective) with columns:
                game_date, home_team, away_team, home_score, away_score,
                home_ml, away_ml, home_ml_decimal, away_ml_decimal,
                home_implied_prob, away_implied_prob, spread, total,
                secondHalfTotal, home_win
            team_log: One row per team per game (chronological) with columns:
                team, game_date, pts_for, pts_against, is_home, margin,
                win, total_pts, and all rolling features

        Returns:
            DataFrame with columns: game_date, home_team, away_team,
            plus one or more new feature columns. Will be merged onto
            the main dataset by (game_date, home_team, away_team).
        """
        ...
