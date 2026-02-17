"""
Sub-agent registry. Auto-discovers and runs all registered feature agents.
"""
import pandas as pd
from src.features.base import SubAgent

# All agents register themselves here on import
_AGENTS: list[SubAgent] = []


def register(agent: SubAgent):
    """Register a sub-agent instance."""
    _AGENTS.append(agent)


def get_agents() -> list[SubAgent]:
    """Return all registered agents."""
    return list(_AGENTS)


def compute_all_features(
    games: pd.DataFrame,
    team_log: pd.DataFrame,
) -> pd.DataFrame:
    """
    Run all registered sub-agents and merge their features onto the games df.

    Returns the games DataFrame augmented with all sub-agent features.
    """
    # Import all agent modules to trigger registration
    from src.features import (  # noqa: F401
        spread_predictor,
        situational,
        market_disagreement,
        pace_mismatch,
        ats_performance,
        trend,
        opponent_adjusted,
    )

    result = games.copy()
    merge_keys = ["game_date", "home_team", "away_team"]

    for agent in _AGENTS:
        print(f"  Running sub-agent: {agent.name}...")
        features = agent.compute_features(games, team_log)

        # Validate output
        for key in merge_keys:
            assert key in features.columns, (
                f"Agent {agent.name} missing merge key '{key}'"
            )

        new_cols = [c for c in features.columns if c not in merge_keys]
        print(f"    -> {len(new_cols)} features: {new_cols}")

        result = result.merge(features, on=merge_keys, how="left")

    total_new = len(result.columns) - len(games.columns)
    print(f"  Total new features from sub-agents: {total_new}")
    return result
