"""
Market Disagreement Sub-Agent.

Finds edges by comparing different market signals against each other:
- Spread-implied probability vs moneyline-implied probability
- Total (O/U) as a pace/scoring environment signal
- Second-half total vs full-game total (market's view on pacing)
- Odds movement proxies (home vs away vig balance)
"""
import numpy as np
import pandas as pd
from src.features.base import SubAgent
from src.features import registry


def spread_to_implied_prob(spread: float) -> float:
    """
    Convert point spread to approximate home win probability.

    Uses the empirical relationship: each point of spread ≈ 2.8-3% win probability,
    with 50% baseline. Home teams at -7 win ~70% of the time.
    """
    if pd.isna(spread):
        return np.nan
    return 1 / (1 + 10 ** (-spread / 7.5))


class MarketDisagreementAgent(SubAgent):
    @property
    def name(self) -> str:
        return "market"

    def compute_features(
        self,
        games: pd.DataFrame,
        team_log: pd.DataFrame,
    ) -> pd.DataFrame:
        merge_keys = ["game_date", "home_team", "away_team"]
        result = games[merge_keys].copy()

        # --- Spread vs Moneyline disagreement ---
        if "spread" in games.columns:
            spread_prob = games["spread"].apply(spread_to_implied_prob)
            ml_prob = games["home_implied_prob"]

            # Positive = ML favors home more than spread does
            result["ml_vs_spread_gap"] = ml_prob - spread_prob
            result["ml_vs_spread_gap_abs"] = (ml_prob - spread_prob).abs()

        # --- Total points as game environment signal ---
        if "total" in games.columns:
            result["total_points_line"] = games["total"]
            # High-total games = faster pace = more variance
            result["is_high_total"] = (games["total"] > 220).astype(float)
            result["is_low_total"] = (games["total"] < 205).astype(float)

        # --- Second half total vs first half implied ---
        if "secondHalfTotal" in games.columns and "total" in games.columns:
            first_half_implied = games["total"] - games["secondHalfTotal"]
            result["half_total_ratio"] = (
                games["secondHalfTotal"] / first_half_implied.replace(0, np.nan)
            )

        # --- Vig balance (how lopsided is the ML market?) ---
        # Total implied prob > 100% is the vig. If it's heavily skewed,
        # the book is shading one side (more public money there)
        total_implied = games["home_implied_prob"] + games["away_implied_prob"]
        home_vig_share = games["home_implied_prob"] / total_implied
        result["home_vig_share"] = home_vig_share
        # If vig share is far from raw implied prob, the book is shading
        no_vig_prob = games["home_implied_prob"] / total_implied
        result["vig_adjustment"] = games["home_implied_prob"] - no_vig_prob

        # --- Favorite/underdog magnitude ---
        result["favorite_magnitude"] = (
            games["home_implied_prob"] - games["away_implied_prob"]
        ).abs()
        result["is_tossup"] = (result["favorite_magnitude"] < 0.06).astype(float)
        result["is_heavy_fav"] = (result["favorite_magnitude"] > 0.25).astype(float)

        return result


# Register on import
registry.register(MarketDisagreementAgent())
