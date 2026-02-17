"""
Data loading and dataset construction for moneyline prediction.

Loads raw NBA game data from oddsData.csv (which has scores + moneyline odds),
builds rolling features with .shift(1) to prevent leakage, and splits into
train/validate/calibrate/holdout sets.
"""
import pandas as pd
import numpy as np
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent.parent.parent))
from src.config import (
    DATA_DIR, SPLITS, ROLLING_WINDOWS, STAT_COLS,
    TEAM_NAME_TO_ABBREV, RANDOM_SEED,
)


def american_to_decimal(american_odds: float) -> float:
    """Convert American odds (-150, +200) to decimal odds (1.667, 3.0)."""
    if pd.isna(american_odds) or american_odds == 0:
        return np.nan
    if american_odds >= 100:
        return (american_odds / 100) + 1
    else:
        return (100 / abs(american_odds)) + 1


def american_to_implied_prob(american_odds: float) -> float:
    """Convert American odds to implied probability (no-vig)."""
    if pd.isna(american_odds) or american_odds == 0:
        return np.nan
    if american_odds >= 100:
        return 100 / (american_odds + 100)
    else:
        return abs(american_odds) / (abs(american_odds) + 100)


def load_odds_data() -> pd.DataFrame:
    """
    Load oddsData.csv and restructure into one row per game (home perspective).
    
    Returns DataFrame with columns:
        game_date, home_team, away_team, home_score, away_score,
        home_ml (American), away_ml (American), home_ml_decimal, away_ml_decimal,
        home_implied_prob, away_implied_prob, home_win (target)
    """
    path = DATA_DIR / "oddsData.csv"
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    
    # Map team names to abbreviations
    df["team_abbrev"] = df["team"].map(TEAM_NAME_TO_ABBREV)
    df["opp_abbrev"] = df["opponent"].map(TEAM_NAME_TO_ABBREV)
    
    # Filter to home games only (each game appears twice — once per team)
    home_df = df[df["home/visitor"] == "vs"].copy()
    
    home_df = home_df.rename(columns={
        "date": "game_date",
        "team_abbrev": "home_team",
        "opp_abbrev": "away_team",
        "score": "home_score",
        "opponentScore": "away_score",
        "moneyLine": "home_ml",
        "opponentMoneyLine": "away_ml",
    })
    
    # Convert odds
    home_df["home_ml_decimal"] = home_df["home_ml"].apply(american_to_decimal)
    home_df["away_ml_decimal"] = home_df["away_ml"].apply(american_to_decimal)
    home_df["home_implied_prob"] = home_df["home_ml"].apply(american_to_implied_prob)
    home_df["away_implied_prob"] = home_df["away_ml"].apply(american_to_implied_prob)
    
    # Target: did home team win?
    home_df["home_win"] = (home_df["home_score"] > home_df["away_score"]).astype(int)
    
    # Keep only what we need
    cols = [
        "game_date", "home_team", "away_team",
        "home_score", "away_score",
        "home_ml", "away_ml", "home_ml_decimal", "away_ml_decimal",
        "home_implied_prob", "away_implied_prob",
        "home_win",
    ]
    result = home_df[cols].dropna(subset=["home_team", "away_team"]).copy()
    result = result.sort_values("game_date").reset_index(drop=True)
    
    return result


def build_team_rolling_features(games_df: pd.DataFrame) -> pd.DataFrame:
    """
    From the home-perspective games DataFrame, compute per-team rolling stats.
    
    For each team, we look at ALL their games (home and away) in chronological
    order, compute rolling means with .shift(1), then attach those features
    back to each game for both the home and away team.
    """
    # Build a flat team-game log: one row per team per game
    home_rows = games_df[["game_date", "home_team", "home_score", "away_score"]].copy()
    home_rows = home_rows.rename(columns={"home_team": "team", "home_score": "pts_for", "away_score": "pts_against"})
    home_rows["is_home"] = 1
    
    away_rows = games_df[["game_date", "away_team", "away_score", "home_score"]].copy()
    away_rows = away_rows.rename(columns={"away_team": "team", "away_score": "pts_for", "home_score": "pts_against"})
    away_rows["is_home"] = 0
    
    team_log = pd.concat([home_rows, away_rows], ignore_index=True)
    team_log = team_log.sort_values(["team", "game_date"]).reset_index(drop=True)
    
    # Derived stats from scores
    team_log["margin"] = team_log["pts_for"] - team_log["pts_against"]
    team_log["win"] = (team_log["margin"] > 0).astype(int)
    team_log["total_pts"] = team_log["pts_for"] + team_log["pts_against"]
    
    # Rolling features with .shift(1) — CRITICAL for leakage prevention
    roll_cols = ["pts_for", "pts_against", "margin", "win", "total_pts"]
    
    for window in ROLLING_WINDOWS:
        for col in roll_cols:
            feat_name = f"{col}_roll{window}"
            team_log[feat_name] = (
                team_log.groupby("team")[col]
                .transform(lambda x: x.shift(1).rolling(window, min_periods=3).mean())
            )
    
    # Back-to-back detection
    team_log["prev_game_date"] = team_log.groupby("team")["game_date"].shift(1)
    team_log["rest_days"] = (team_log["game_date"] - team_log["prev_game_date"]).dt.days
    team_log["is_b2b"] = (team_log["rest_days"] == 1).astype(int)
    
    # Win streak (rolling last 5)
    team_log["win_streak_5"] = (
        team_log.groupby("team")["win"]
        .transform(lambda x: x.shift(1).rolling(5, min_periods=1).sum())
    )
    
    # Drop raw game stats (only keep rolling features + metadata)
    feature_cols = ["team", "game_date", "rest_days", "is_b2b", "win_streak_5"]
    feature_cols += [c for c in team_log.columns if "_roll" in c]
    
    team_features = team_log[feature_cols].copy()
    
    return team_features


def build_dataset() -> pd.DataFrame:
    """
    Build the complete dataset: games + rolling features for both teams + odds.
    
    Returns one row per game with:
    - Home team rolling features (h_*)
    - Away team rolling features (a_*)
    - Odds features (implied probabilities, decimal odds)
    - Target: home_win
    """
    print("Loading odds data...")
    games = load_odds_data()
    print(f"  {len(games)} games loaded ({games['game_date'].min().date()} to {games['game_date'].max().date()})")
    
    print("Computing rolling features...")
    team_features = build_team_rolling_features(games)
    
    # Merge home team features
    home_feats = team_features.copy()
    home_feats.columns = [f"h_{c}" if c not in ("team", "game_date") else c for c in home_feats.columns]
    dataset = games.merge(
        home_feats, left_on=["game_date", "home_team"], right_on=["game_date", "team"], how="left"
    ).drop(columns=["team"])
    
    # Merge away team features
    away_feats = team_features.copy()
    away_feats.columns = [f"a_{c}" if c not in ("team", "game_date") else c for c in away_feats.columns]
    dataset = dataset.merge(
        away_feats, left_on=["game_date", "away_team"], right_on=["game_date", "team"], how="left"
    ).drop(columns=["team"])
    
    # Differential features (home - away)
    for window in ROLLING_WINDOWS:
        for col in ["pts_for", "pts_against", "margin", "win", "total_pts"]:
            h_col = f"h_{col}_roll{window}"
            a_col = f"a_{col}_roll{window}"
            if h_col in dataset.columns and a_col in dataset.columns:
                dataset[f"diff_{col}_roll{window}"] = dataset[h_col] - dataset[a_col]
    
    # Rest advantage
    dataset["rest_advantage"] = dataset["h_rest_days"].fillna(3) - dataset["a_rest_days"].fillna(3)
    dataset["both_b2b"] = dataset["h_is_b2b"].fillna(0) * dataset["a_is_b2b"].fillna(0)
    
    # Drop rows where we don't have enough rolling data
    dataset = dataset.dropna(subset=[f"h_pts_for_roll{ROLLING_WINDOWS[-1]}",
                                      f"a_pts_for_roll{ROLLING_WINDOWS[-1]}"])
    
    print(f"  {len(dataset)} games with complete features")
    return dataset


def split_dataset(df: pd.DataFrame) -> dict:
    """Split dataset by time period according to config.SPLITS."""
    splits = {}
    for name, bounds in SPLITS.items():
        mask = (df["game_date"] >= bounds["start"]) & (df["game_date"] <= bounds["end"])
        splits[name] = df[mask].copy()
        print(f"  {name}: {len(splits[name])} games ({bounds['start']} to {bounds['end']})")
    return splits


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return the list of feature columns (everything that's not metadata or target)."""
    exclude = {
        "game_date", "home_team", "away_team",
        "home_score", "away_score",
        "home_ml", "away_ml",
        "home_win",
    }
    return [c for c in df.columns if c not in exclude]


if __name__ == "__main__":
    dataset = build_dataset()
    splits = split_dataset(dataset)
    
    print("\nFeature columns:")
    features = get_feature_columns(dataset)
    for f in features:
        print(f"  {f}")
    print(f"\nTotal features: {len(features)}")
    
    # Save for inspection
    dataset.to_csv(DATA_DIR / "ml_dataset.csv", index=False)
    print(f"\nDataset saved to {DATA_DIR / 'ml_dataset.csv'}")
