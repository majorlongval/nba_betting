"""
Opponent-Adjusted Performance Sub-Agent.

Adjusts rolling stats by opponent quality. Raw margin and win rate can be
misleading — a team beating weak opponents looks the same as one beating
strong opponents. This agent weights performance by opponent strength to
surface teams that are genuinely better (or worse) than their raw stats suggest.

Features:
- Opponent-adjusted margin: margin * opponent's win rate (beating good teams scores higher)
- Strength of schedule: average opponent win rate over last 10 games
- Differentials (home minus away)
- SOS vs record gap (easy-schedule teams that look better than they are)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from src.features.base import SubAgent
from src.features import registry


class OpponentAdjustedAgent(SubAgent):
    @property
    def name(self) -> str:
        return "opp_adj"

    def compute_features(
        self,
        games: pd.DataFrame,
        team_log: pd.DataFrame,
    ) -> pd.DataFrame:
        merge_keys = ["game_date", "home_team", "away_team"]
        result = games[merge_keys].copy()

        # Build per-team opponent-adjusted stats
        opp_stats = self._compute_opponent_adjusted(games, team_log)

        # Merge for home team
        home_opp = opp_stats.copy()
        home_opp.columns = [
            f"h_{c}" if c not in ("team", "game_date") else c
            for c in home_opp.columns
        ]
        result = result.merge(
            home_opp, left_on=["game_date", "home_team"],
            right_on=["game_date", "team"], how="left",
        ).drop(columns=["team"])

        # Merge for away team
        away_opp = opp_stats.copy()
        away_opp.columns = [
            f"a_{c}" if c not in ("team", "game_date") else c
            for c in away_opp.columns
        ]
        result = result.merge(
            away_opp, left_on=["game_date", "away_team"],
            right_on=["game_date", "team"], how="left",
        ).drop(columns=["team"])

        # Differential features
        result["diff_adj_margin_10"] = (
            result["h_adj_margin_10"] - result["a_adj_margin_10"]
        )
        result["diff_sos_10"] = (
            result["h_sos_10"] - result["a_sos_10"]
        )

        # SOS vs record gap: team's win rate minus their SOS
        # Positive = team's record is inflated by a weak schedule
        # Negative = team's record is depressed by a tough schedule
        # We need each team's own win rate to compare
        result = result.merge(
            games[merge_keys + ["home_implied_prob"]],
            on=merge_keys, how="left",
        )
        # Use home team's SOS vs their own win rate proxy from the opp_stats
        result["sos_vs_record_gap"] = (
            result["h_own_win_rate_10"] - result["h_sos_10"]
        )
        result.drop(columns=["home_implied_prob"], inplace=True)

        # Fill NaN with sensible defaults and cast to float32
        result["h_adj_margin_10"] = result["h_adj_margin_10"].fillna(0.0).astype(np.float32)
        result["a_adj_margin_10"] = result["a_adj_margin_10"].fillna(0.0).astype(np.float32)
        result["h_sos_10"] = result["h_sos_10"].fillna(0.5).astype(np.float32)
        result["a_sos_10"] = result["a_sos_10"].fillna(0.5).astype(np.float32)
        result["diff_adj_margin_10"] = result["diff_adj_margin_10"].fillna(0.0).astype(np.float32)
        result["diff_sos_10"] = result["diff_sos_10"].fillna(0.0).astype(np.float32)
        result["sos_vs_record_gap"] = result["sos_vs_record_gap"].fillna(0.0).astype(np.float32)

        # Drop intermediate column used for sos_vs_record_gap
        if "h_own_win_rate_10" in result.columns:
            result.drop(columns=["h_own_win_rate_10"], inplace=True)
        if "a_own_win_rate_10" in result.columns:
            result.drop(columns=["a_own_win_rate_10"], inplace=True)

        return result

    def _compute_opponent_adjusted(
        self,
        games: pd.DataFrame,
        team_log: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Compute opponent-adjusted stats per team per game.

        Strategy:
        1. Build a game log with each team's opponent identified
        2. Look up opponent's rolling win rate at the time of each game
        3. Compute adjusted margin = margin * opponent_win_rate
        4. Compute SOS = rolling mean of opponent win rates
        """
        # Step 1: Build per-team game log with opponent identity
        # Home team rows
        home_rows = games[["game_date", "home_team", "away_team", "home_score", "away_score"]].copy()
        home_rows = home_rows.rename(columns={
            "home_team": "team", "away_team": "opponent",
        })
        home_rows["margin"] = home_rows["home_score"] - home_rows["away_score"]

        # Away team rows
        away_rows = games[["game_date", "home_team", "away_team", "home_score", "away_score"]].copy()
        away_rows = away_rows.rename(columns={
            "away_team": "team", "home_team": "opponent",
        })
        away_rows["margin"] = away_rows["away_score"] - away_rows["home_score"]

        game_log = pd.concat(
            [home_rows[["team", "opponent", "game_date", "margin"]],
             away_rows[["team", "opponent", "game_date", "margin"]]],
            ignore_index=True,
        )
        game_log = game_log.sort_values(["team", "game_date"]).reset_index(drop=True)

        # Step 2: Get each team's rolling win rate from team_log
        # This serves as opponent quality metric
        team_win_rates = team_log[["team", "game_date", "win"]].copy()
        team_win_rates = team_win_rates.drop_duplicates(
            subset=["team", "game_date"], keep="first",
        )
        # Compute each team's rolling win rate (shifted so it reflects
        # their record GOING INTO each game, not after)
        team_win_rates = team_win_rates.sort_values(["team", "game_date"])
        team_win_rates["own_win_rate_10"] = (
            team_win_rates.groupby("team")["win"]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=3).mean())
        )

        # Step 3: Look up opponent's win rate at time of game
        # Merge opponent's win rate onto our game log
        opp_win_rates = team_win_rates[["team", "game_date", "own_win_rate_10"]].copy()
        opp_win_rates = opp_win_rates.rename(columns={
            "team": "opponent",
            "own_win_rate_10": "opp_win_rate_10",
        })

        game_log = game_log.merge(
            opp_win_rates,
            on=["opponent", "game_date"],
            how="left",
        )

        # Step 4: Compute adjusted margin and SOS
        # Adjusted margin: weight margin by opponent quality
        # Beating a 0.7 win-rate team by 10 = 7.0 adjusted
        # Beating a 0.3 win-rate team by 10 = 3.0 adjusted
        game_log["adj_margin"] = game_log["margin"] * game_log["opp_win_rate_10"].fillna(0.5)
        game_log["win"] = (game_log["margin"] > 0).astype(float)

        # Rolling opponent-adjusted margin with shift(1)
        game_log["adj_margin_10"] = (
            game_log.groupby("team")["adj_margin"]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=3).mean())
        )

        # SOS: average opponent win rate over last 10 games with shift(1)
        game_log["sos_10"] = (
            game_log.groupby("team")["opp_win_rate_10"]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=3).mean())
        )

        # Own win rate (for SOS vs record gap computation)
        game_log["own_win_rate_10"] = (
            game_log.groupby("team")["win"]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=3).mean())
        )

        output_cols = ["team", "game_date", "adj_margin_10", "sos_10", "own_win_rate_10"]
        result = game_log[output_cols].copy()
        result = result.drop_duplicates(subset=["team", "game_date"], keep="first")
        return result


# Register on import
registry.register(OpponentAdjustedAgent())
