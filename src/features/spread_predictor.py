"""
Spread Predictor Sub-Agent.

Trains a separate XGBoost regression model to predict point margin
(home_score - away_score). The predicted spread is then used as a feature
in the main classification model.

Why this works: The regression model captures different patterns than the
classifier. A team might be correctly favored but by the wrong amount.
The predicted margin gives a continuous signal that the classifier can use.
"""
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from src.features.base import SubAgent
from src.features import registry
from src.config import RANDOM_SEED, SPLITS


class SpreadPredictor(SubAgent):
    @property
    def name(self) -> str:
        return "spread_pred"

    def compute_features(
        self,
        games: pd.DataFrame,
        team_log: pd.DataFrame,
    ) -> pd.DataFrame:
        merge_keys = ["game_date", "home_team", "away_team"]
        result = games[merge_keys].copy()

        # --- Feature: predicted spread from regression model ---
        # Use the same rolling features that are already in team_log
        # to train a regression model predicting margin

        # Build feature matrix from team_log (same as main pipeline)
        feature_df = self._build_spread_features(games, team_log)

        # Split by time — train on training period only
        train_end = pd.Timestamp(SPLITS["train"]["end"])
        cal_end = pd.Timestamp(SPLITS["calibrate"]["end"])

        train_mask = feature_df["game_date"] <= train_end
        future_mask = feature_df["game_date"] > train_end

        feature_cols = [c for c in feature_df.columns
                        if c not in merge_keys + ["margin", "game_date"]]

        X_train = feature_df.loc[train_mask, feature_cols].values
        y_train = feature_df.loc[train_mask, "margin"].values

        # Train regression model (lightweight — fast)
        reg = XGBRegressor(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.7,
            random_state=RANDOM_SEED,
            tree_method="hist",
        )
        reg.fit(X_train, y_train, verbose=False)

        # Predict for ALL games (train predictions are in-sample but shifted,
        # so they still use only past data via rolling features)
        all_X = feature_df[feature_cols].values
        feature_df["spread_pred_margin"] = reg.predict(all_X)

        # Merge back
        result = result.merge(
            feature_df[merge_keys + ["spread_pred_margin"]],
            on=merge_keys,
            how="left",
        )

        # --- Feature: spread prediction vs actual spread line ---
        # Positive = model thinks home wins by more than the line says
        if "spread" in games.columns:
            result = result.merge(
                games[merge_keys + ["spread"]],
                on=merge_keys,
                how="left",
            )
            result["spread_pred_vs_line"] = (
                result["spread_pred_margin"] - result["spread"]
            )
            result.drop(columns=["spread"], inplace=True)

        # --- Feature: predicted margin confidence (abs value) ---
        result["spread_pred_confidence"] = result["spread_pred_margin"].abs()

        return result

    def _build_spread_features(
        self,
        games: pd.DataFrame,
        team_log: pd.DataFrame,
    ) -> pd.DataFrame:
        """Build feature matrix for spread regression from team_log."""
        merge_keys = ["game_date", "home_team", "away_team"]

        # Get rolling features for home team
        roll_cols = [c for c in team_log.columns
                     if "_roll" in c or c in ("rest_days", "is_b2b", "win_streak_5")]
        home_feats = team_log[["team", "game_date"] + roll_cols].copy()
        home_feats.columns = (
            ["team", "game_date"]
            + [f"h_{c}" for c in roll_cols]
        )

        away_feats = team_log[["team", "game_date"] + roll_cols].copy()
        away_feats.columns = (
            ["team", "game_date"]
            + [f"a_{c}" for c in roll_cols]
        )

        # Merge onto games
        df = games[merge_keys + ["home_score", "away_score"]].copy()
        df["margin"] = df["home_score"] - df["away_score"]

        df = df.merge(
            home_feats, left_on=["game_date", "home_team"],
            right_on=["game_date", "team"], how="left",
        ).drop(columns=["team"])

        df = df.merge(
            away_feats, left_on=["game_date", "away_team"],
            right_on=["game_date", "team"], how="left",
        ).drop(columns=["team"])

        # Differentials
        for col in roll_cols:
            if "_roll" in col:
                h_col = f"h_{col}"
                a_col = f"a_{col}"
                if h_col in df.columns and a_col in df.columns:
                    df[f"d_{col}"] = df[h_col] - df[a_col]

        df.drop(columns=["home_score", "away_score"], inplace=True)
        df.dropna(subset=[c for c in df.columns if c.startswith("h_")], inplace=True)
        # Drop duplicate game rows from doubleheaders in team_log
        df = df.drop_duplicates(subset=["game_date", "home_team", "away_team"], keep="first")

        return df


# Register on import
registry.register(SpreadPredictor())
