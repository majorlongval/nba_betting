"""
Pace Mismatch Sub-Agent.

Captures tempo-related edges:
- Rolling game pace (total points as proxy)
- Pace differential between teams
- Expected vs actual total line (market mispricing)
- High-variance games (fast-paced matchups have more upset potential)
"""
import numpy as np
import pandas as pd
from src.features.base import SubAgent
from src.features import registry


class PaceMismatchAgent(SubAgent):
    @property
    def name(self) -> str:
        return "pace"

    def compute_features(
        self,
        games: pd.DataFrame,
        team_log: pd.DataFrame,
    ) -> pd.DataFrame:
        merge_keys = ["game_date", "home_team", "away_team"]
        result = games[merge_keys].copy()

        pace = self._compute_pace_features(team_log)

        # Merge home team
        home_pace = pace.copy()
        home_pace.columns = [
            f"h_{c}" if c not in ("team", "game_date") else c
            for c in home_pace.columns
        ]
        result = result.merge(
            home_pace, left_on=["game_date", "home_team"],
            right_on=["game_date", "team"], how="left",
        ).drop(columns=["team"])

        # Merge away team
        away_pace = pace.copy()
        away_pace.columns = [
            f"a_{c}" if c not in ("team", "game_date") else c
            for c in away_pace.columns
        ]
        result = result.merge(
            away_pace, left_on=["game_date", "away_team"],
            right_on=["game_date", "team"], how="left",
        ).drop(columns=["team"])

        # Game-level pace features
        # Expected total from team paces: average of both teams' rolling totals
        result["expected_total"] = (
            (result["h_pace_10"].fillna(200) + result["a_pace_10"].fillna(200)) / 2
        )

        # Compare expected total to the actual total line
        if "total" in games.columns:
            result = result.merge(
                games[merge_keys + ["total"]], on=merge_keys, how="left",
            )
            result["pace_vs_total_line"] = result["expected_total"] - result["total"]
            result.drop(columns=["total"], inplace=True)
        else:
            result["pace_vs_total_line"] = 0.0

        # Pace differential (which team controls tempo)
        result["pace_diff"] = result["h_pace_10"].fillna(0) - result["a_pace_10"].fillna(0)

        # Combined variance (higher = more unpredictable matchup)
        result["combined_variance"] = (
            result["h_scoring_var"].fillna(0) + result["a_scoring_var"].fillna(0)
        )

        # Offensive vs defensive mismatch
        # Fast offense vs slow defense = possible scoring explosion
        result["offense_pace_mismatch"] = (
            result["h_off_pace_10"].fillna(0) - result["a_def_pace_10"].fillna(0)
        )

        # Clean up intermediate columns
        drop_cols = [c for c in result.columns
                     if c.startswith(("h_pace", "a_pace", "h_off", "a_off",
                                      "h_def", "a_def", "h_scoring", "a_scoring"))]
        result.drop(columns=drop_cols + ["expected_total"], inplace=True)

        return result

    def _compute_pace_features(self, team_log: pd.DataFrame) -> pd.DataFrame:
        df = team_log.copy()

        # Pace proxy: total points per game
        # (Already have total_pts but compute our own rolling to avoid confusion)
        df["pace_10"] = (
            df.groupby("team")["total_pts"]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=5).mean())
        )

        # Offensive pace: points scored
        df["off_pace_10"] = (
            df.groupby("team")["pts_for"]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=5).mean())
        )

        # Defensive pace: points allowed
        df["def_pace_10"] = (
            df.groupby("team")["pts_against"]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=5).mean())
        )

        # Scoring variance (higher = less predictable)
        df["scoring_var"] = (
            df.groupby("team")["pts_for"]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=5).var())
        )

        output_cols = [
            "team", "game_date",
            "pace_10", "off_pace_10", "def_pace_10", "scoring_var",
        ]
        result = df[output_cols].copy()
        result = result.drop_duplicates(subset=["team", "game_date"], keep="first")
        return result


# Register on import
registry.register(PaceMismatchAgent())
