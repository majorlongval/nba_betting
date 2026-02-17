"""
Situational Sub-Agent.

Captures scheduling and situational edges the market may not price perfectly:
- Blowout hangover (letdown after big wins)
- Fatigue patterns (3-in-4 nights, 4-in-6 nights)
- Season phase (early chaos vs late-season form)
- Home/away performance splits
- Close-game clutch factor
- Scoring consistency (variance)
"""
import numpy as np
import pandas as pd
from src.features.base import SubAgent
from src.features import registry
from src.config import ROLLING_WINDOWS


class SituationalAgent(SubAgent):
    @property
    def name(self) -> str:
        return "situational"

    def compute_features(
        self,
        games: pd.DataFrame,
        team_log: pd.DataFrame,
    ) -> pd.DataFrame:
        merge_keys = ["game_date", "home_team", "away_team"]
        result = games[merge_keys].copy()

        # Compute per-team situational features from team_log
        sit = self._compute_team_situational(team_log)

        # Merge for home team
        home_sit = sit.copy()
        home_sit.columns = [
            f"h_{c}" if c not in ("team", "game_date") else c
            for c in home_sit.columns
        ]
        result = result.merge(
            home_sit, left_on=["game_date", "home_team"],
            right_on=["game_date", "team"], how="left",
        ).drop(columns=["team"])

        # Merge for away team
        away_sit = sit.copy()
        away_sit.columns = [
            f"a_{c}" if c not in ("team", "game_date") else c
            for c in away_sit.columns
        ]
        result = result.merge(
            away_sit, left_on=["game_date", "away_team"],
            right_on=["game_date", "team"], how="left",
        ).drop(columns=["team"])

        # Differential features
        sit_cols = [c for c in home_sit.columns if c.startswith("h_")]
        for h_col in sit_cols:
            a_col = h_col.replace("h_", "a_", 1)
            if a_col in result.columns:
                diff_name = h_col.replace("h_", "sit_diff_", 1)
                result[diff_name] = result[h_col] - result[a_col]

        # Season phase features (from game date directly)
        result["season_month"] = pd.to_datetime(result["game_date"]).dt.month
        # Early season (Oct-Nov) = more variance, late season (Mar-Apr) = more predictable
        result["is_early_season"] = result["season_month"].isin([10, 11]).astype(int)
        result["is_late_season"] = result["season_month"].isin([3, 4]).astype(int)
        result.drop(columns=["season_month"], inplace=True)

        return result

    def _compute_team_situational(self, team_log: pd.DataFrame) -> pd.DataFrame:
        """Compute situational features per team per game."""
        df = team_log.copy()

        # --- Blowout hangover ---
        # Did this team win by 20+ in their last game?
        df["prev_margin"] = df.groupby("team")["margin"].shift(1)
        df["prev_blowout_win"] = (df["prev_margin"] >= 20).astype(float)
        df["prev_blowout_loss"] = (df["prev_margin"] <= -20).astype(float)
        # Was last game close (decided by 5 or fewer)?
        df["prev_close_game"] = (df["prev_margin"].abs() <= 5).astype(float)

        # --- Extended fatigue ---
        # Games in last 4 days (3-in-4 scenario)
        # Games in last 6 days (4-in-6 scenario)
        df["prev_game_date_2"] = df.groupby("team")["game_date"].shift(2)
        df["prev_game_date_3"] = df.groupby("team")["game_date"].shift(3)

        df["days_for_3_games"] = (
            df["game_date"] - df["prev_game_date_2"]
        ).dt.days
        df["is_3in4"] = (df["days_for_3_games"] <= 4).astype(float)

        df["days_for_4_games"] = (
            df["game_date"] - df["prev_game_date_3"]
        ).dt.days
        df["is_4in6"] = (df["days_for_4_games"] <= 6).astype(float)

        # --- Close-game clutch factor ---
        # Win rate in close games (margin <= 5) over last 10 games
        df["close_win"] = ((df["margin"].abs() <= 5) & (df["margin"] > 0)).astype(float)
        df["close_game_flag"] = (df["margin"].abs() <= 5).astype(float)
        df["clutch_wins_10"] = (
            df.groupby("team")["close_win"]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=3).sum())
        )
        df["clutch_games_10"] = (
            df.groupby("team")["close_game_flag"]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=3).sum())
        )
        df["clutch_rate_10"] = df["clutch_wins_10"] / df["clutch_games_10"].replace(0, np.nan)

        # --- Scoring consistency (lower variance = more predictable) ---
        df["pts_std_10"] = (
            df.groupby("team")["pts_for"]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=5).std())
        )

        # --- Home/away split performance ---
        # Rolling win rate in home games vs away games
        df["home_win"] = (df["is_home"] * df["win"]).astype(float)
        df["away_win"] = ((1 - df["is_home"]) * df["win"]).astype(float)

        df["home_win_rate_10"] = (
            df.groupby("team")["home_win"]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=3).mean())
        )
        df["away_win_rate_10"] = (
            df.groupby("team")["away_win"]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=3).mean())
        )

        # --- Momentum: win rate trend (last 5 vs last 10) ---
        df["win_rate_5"] = (
            df.groupby("team")["win"]
            .transform(lambda x: x.shift(1).rolling(5, min_periods=3).mean())
        )
        df["win_rate_10"] = (
            df.groupby("team")["win"]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=5).mean())
        )
        df["momentum"] = df["win_rate_5"] - df["win_rate_10"]

        # Keep only output columns
        output_cols = [
            "team", "game_date",
            "prev_blowout_win", "prev_blowout_loss", "prev_close_game",
            "is_3in4", "is_4in6",
            "clutch_rate_10", "pts_std_10",
            "home_win_rate_10", "away_win_rate_10",
            "momentum",
        ]
        result = df[output_cols].copy()
        # Drop duplicate (team, game_date) rows — keep first (doubleheaders)
        result = result.drop_duplicates(subset=["team", "game_date"], keep="first")
        return result


# Register on import
registry.register(SituationalAgent())
