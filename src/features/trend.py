"""
Trend / Trajectory Sub-Agent.

Captures whether teams are improving or declining over recent games.
A team trending upward may be undervalued by markets still anchored to
their earlier-season form. Conversely, a team in freefall may still carry
inflated odds from prior success.

Features:
- Rolling 10-game margin slope (linear trend via polyfit)
- Win rate acceleration (5-game vs 10-game differential)
- Differentials (home minus away)
- Trend mismatch (abs difference in slopes — opposite trajectories)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from src.features.base import SubAgent
from src.features import registry


def _margin_slope(margins: pd.Series) -> float:
    """
    Compute linear regression slope of a margin series.

    Uses np.polyfit degree 1. Returns the slope coefficient,
    which represents points-per-game improvement (positive = improving).
    Returns 0.0 if insufficient data or constant values.
    """
    vals = margins.dropna()
    if len(vals) < 3:
        return np.nan
    try:
        x = np.arange(len(vals), dtype=np.float64)
        slope, _ = np.polyfit(x, vals.values.astype(np.float64), 1)
        return slope
    except (np.linalg.LinAlgError, ValueError):
        return 0.0


class TrendAgent(SubAgent):
    @property
    def name(self) -> str:
        return "trend"

    def compute_features(
        self,
        games: pd.DataFrame,
        team_log: pd.DataFrame,
    ) -> pd.DataFrame:
        merge_keys = ["game_date", "home_team", "away_team"]
        result = games[merge_keys].copy()

        # Compute per-team trend features from team_log
        trend = self._compute_team_trends(team_log)

        # Merge for home team
        home_trend = trend.copy()
        home_trend.columns = [
            f"h_{c}" if c not in ("team", "game_date") else c
            for c in home_trend.columns
        ]
        result = result.merge(
            home_trend, left_on=["game_date", "home_team"],
            right_on=["game_date", "team"], how="left",
        ).drop(columns=["team"])

        # Merge for away team
        away_trend = trend.copy()
        away_trend.columns = [
            f"a_{c}" if c not in ("team", "game_date") else c
            for c in away_trend.columns
        ]
        result = result.merge(
            away_trend, left_on=["game_date", "away_team"],
            right_on=["game_date", "team"], how="left",
        ).drop(columns=["team"])

        # Differential features
        result["diff_margin_slope_10"] = (
            result["h_margin_slope_10"] - result["a_margin_slope_10"]
        )
        result["diff_win_rate_accel"] = (
            result["h_win_rate_accel"] - result["a_win_rate_accel"]
        )

        # Trend mismatch: games between teams heading in opposite directions
        # High value = one team improving while the other declines
        result["trend_mismatch"] = (
            result["h_margin_slope_10"] - result["a_margin_slope_10"]
        ).abs()

        # Fill NaN with sensible defaults and cast to float32
        result["h_margin_slope_10"] = result["h_margin_slope_10"].fillna(0.0).astype(np.float32)
        result["a_margin_slope_10"] = result["a_margin_slope_10"].fillna(0.0).astype(np.float32)
        result["h_win_rate_accel"] = result["h_win_rate_accel"].fillna(0.0).astype(np.float32)
        result["a_win_rate_accel"] = result["a_win_rate_accel"].fillna(0.0).astype(np.float32)
        result["diff_margin_slope_10"] = result["diff_margin_slope_10"].fillna(0.0).astype(np.float32)
        result["diff_win_rate_accel"] = result["diff_win_rate_accel"].fillna(0.0).astype(np.float32)
        result["trend_mismatch"] = result["trend_mismatch"].fillna(0.0).astype(np.float32)

        return result

    def _compute_team_trends(self, team_log: pd.DataFrame) -> pd.DataFrame:
        """Compute trend/trajectory features per team per game."""
        df = team_log.copy()

        # --- Margin slope over last 10 games ---
        # Linear regression slope of margin: positive = improving, negative = declining.
        # Uses shift(1) implicitly: the rolling window over shifted margins.
        # We compute this by applying polyfit to the last 10 shifted margins.
        df["margin_slope_10"] = (
            df.groupby("team")["margin"]
            .transform(
                lambda x: x.shift(1).rolling(10, min_periods=5).apply(
                    _margin_slope, raw=False
                )
            )
        )

        # --- Win rate acceleration: short-term vs long-term form ---
        # win_roll5 - win_roll10: positive = hot streak, negative = cooling off.
        # These rolling features already exist in team_log with shift(1) applied,
        # but we compute fresh to ensure correct shift behavior.
        df["win_rate_5"] = (
            df.groupby("team")["win"]
            .transform(lambda x: x.shift(1).rolling(5, min_periods=3).mean())
        )
        df["win_rate_10"] = (
            df.groupby("team")["win"]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=5).mean())
        )
        df["win_rate_accel"] = df["win_rate_5"] - df["win_rate_10"]

        # Keep only output columns
        output_cols = ["team", "game_date", "margin_slope_10", "win_rate_accel"]
        result = df[output_cols].copy()
        result = result.drop_duplicates(subset=["team", "game_date"], keep="first")
        return result


# Register on import
registry.register(TrendAgent())
