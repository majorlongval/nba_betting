"""
ATS Performance Sub-Agent.

Tracks how teams perform Against The Spread (ATS) historically.
Teams that consistently cover the spread may be systematically undervalued
by the market. ATS performance captures a different signal than straight-up
win/loss records — a team can lose games but still cover, indicating the
market overestimates their weakness.

Features:
- Rolling 10-game ATS win rate (home/away)
- Rolling 10-game average ATS margin (home/away)
- Home minus away differentials
- ATS win rate vs ML implied win rate gap (persistent undervaluation signal)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from src.features.base import SubAgent
from src.features import registry


class ATSPerformanceAgent(SubAgent):
    @property
    def name(self) -> str:
        return "ats"

    def compute_features(
        self,
        games: pd.DataFrame,
        team_log: pd.DataFrame,
    ) -> pd.DataFrame:
        merge_keys = ["game_date", "home_team", "away_team"]
        result = games[merge_keys].copy()

        if "spread" not in games.columns:
            # Can't compute ATS without spread data; return empty features
            for col in self._output_columns():
                result[col] = np.float32(0.0)
            return result

        # Build per-team ATS log from games and team_log
        ats_stats = self._compute_team_ats(games)

        # Merge for home team
        home_ats = ats_stats.copy()
        home_ats.columns = [
            f"h_{c}" if c not in ("team", "game_date") else c
            for c in home_ats.columns
        ]
        result = result.merge(
            home_ats, left_on=["game_date", "home_team"],
            right_on=["game_date", "team"], how="left",
        ).drop(columns=["team"])

        # Merge for away team
        away_ats = ats_stats.copy()
        away_ats.columns = [
            f"a_{c}" if c not in ("team", "game_date") else c
            for c in away_ats.columns
        ]
        result = result.merge(
            away_ats, left_on=["game_date", "away_team"],
            right_on=["game_date", "team"], how="left",
        ).drop(columns=["team"])

        # Differential features
        result["diff_ats_win_rate_10"] = (
            result["h_ats_win_rate_10"] - result["a_ats_win_rate_10"]
        )
        result["diff_ats_margin_10"] = (
            result["h_ats_margin_10"] - result["a_ats_margin_10"]
        )

        # ATS win rate vs implied ML win rate gap
        # Teams that consistently cover but market still undervalues them
        # Use home team's ATS rate vs their ML-implied probability
        result = result.merge(
            games[merge_keys + ["home_implied_prob"]],
            on=merge_keys, how="left",
        )
        result["ats_vs_ml_gap"] = (
            result["h_ats_win_rate_10"] - result["home_implied_prob"]
        )
        result.drop(columns=["home_implied_prob"], inplace=True)

        # Fill NaN with sensible defaults and cast to float32
        result["h_ats_win_rate_10"] = result["h_ats_win_rate_10"].fillna(0.5).astype(np.float32)
        result["a_ats_win_rate_10"] = result["a_ats_win_rate_10"].fillna(0.5).astype(np.float32)
        result["h_ats_margin_10"] = result["h_ats_margin_10"].fillna(0.0).astype(np.float32)
        result["a_ats_margin_10"] = result["a_ats_margin_10"].fillna(0.0).astype(np.float32)
        result["diff_ats_win_rate_10"] = result["diff_ats_win_rate_10"].fillna(0.0).astype(np.float32)
        result["diff_ats_margin_10"] = result["diff_ats_margin_10"].fillna(0.0).astype(np.float32)
        result["ats_vs_ml_gap"] = result["ats_vs_ml_gap"].fillna(0.0).astype(np.float32)

        return result

    def _compute_team_ats(self, games: pd.DataFrame) -> pd.DataFrame:
        """
        Build per-team per-game ATS stats from the games DataFrame.

        ATS margin for home team = actual_margin - (-spread) = actual_margin + spread
        (spread is negative for favorites, so home fav at -7 covering by 10: margin=10, ats=10+(-7)=3)

        For away team: ATS margin = -actual_margin - spread = -(actual_margin + spread)
        """
        # Build home team rows
        home_rows = games[["game_date", "home_team", "home_score", "away_score", "spread"]].copy()
        home_rows["team"] = home_rows["home_team"]
        home_rows["actual_margin"] = home_rows["home_score"] - home_rows["away_score"]
        # ATS margin: actual_margin + spread (spread is from home perspective)
        # spread is typically negative for home favorite
        # e.g., home -7 wins by 10: ats_margin = 10 + (-7) = 3 (covered by 3)
        home_rows["ats_margin"] = home_rows["actual_margin"] + home_rows["spread"]
        home_rows["ats_cover"] = (home_rows["ats_margin"] > 0).astype(float)
        home_rows = home_rows[["team", "game_date", "ats_margin", "ats_cover"]]

        # Build away team rows (flip the ATS margin)
        away_rows = games[["game_date", "away_team", "home_score", "away_score", "spread"]].copy()
        away_rows["team"] = away_rows["away_team"]
        away_rows["actual_margin"] = away_rows["away_score"] - away_rows["home_score"]
        away_rows["ats_margin"] = -(games["home_score"] - games["away_score"] + games["spread"])
        away_rows["ats_cover"] = (away_rows["ats_margin"] > 0).astype(float)
        away_rows = away_rows[["team", "game_date", "ats_margin", "ats_cover"]]

        # Combine and sort
        ats_log = pd.concat([home_rows, away_rows], ignore_index=True)
        ats_log = ats_log.sort_values(["team", "game_date"]).reset_index(drop=True)

        # Rolling ATS stats with shift(1) to prevent leakage
        ats_log["ats_win_rate_10"] = (
            ats_log.groupby("team")["ats_cover"]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=3).mean())
        )
        ats_log["ats_margin_10"] = (
            ats_log.groupby("team")["ats_margin"]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=3).mean())
        )

        output_cols = ["team", "game_date", "ats_win_rate_10", "ats_margin_10"]
        result = ats_log[output_cols].copy()
        result = result.drop_duplicates(subset=["team", "game_date"], keep="first")
        return result

    def _output_columns(self) -> list[str]:
        """List of all output feature columns (for fallback when spread is missing)."""
        return [
            "h_ats_win_rate_10", "a_ats_win_rate_10",
            "h_ats_margin_10", "a_ats_margin_10",
            "diff_ats_win_rate_10", "diff_ats_margin_10",
            "ats_vs_ml_gap",
        ]


# Register on import
registry.register(ATSPerformanceAgent())
