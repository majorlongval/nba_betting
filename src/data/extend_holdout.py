"""
Extend the holdout period by merging additional data sources.

Combines three data sources into a unified dataset:
1. oddsData.csv (2007-2023) — primary data with moneyline + spread + O/U
2. dual_sided_2014_2025.csv (2015-2026) — game scores only, fills the gap
3. oddsportal_ml_2024_2025.csv (2024-25 season) — moneyline odds in decimal

The gap period (Jan 2023 - Oct 2024) uses scores only for rolling feature
continuity. The 2024-25 season from oddsportal provides actual ML odds for
extended holdout evaluation.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd
import numpy as np
from src.config import (
    DATA_DIR, SPLITS, ROLLING_WINDOWS,
    TEAM_NAME_TO_ABBREV, RANDOM_SEED,
)
from src.data.loader import (
    load_odds_data, build_team_log, enrich_team_log,
    get_team_feature_columns, get_feature_columns,
    american_to_decimal, american_to_implied_prob,
)

# ── Team name mappings ──────────────────────────────────────────────────────

# oddsportal full names → oddsData short names (used in TEAM_NAME_TO_ABBREV)
ODDSPORTAL_TO_ODDS_NAME = {
    "Atlanta Hawks": "Atlanta",
    "Boston Celtics": "Boston",
    "Brooklyn Nets": "Brooklyn",
    "Charlotte Hornets": "Charlotte",
    "Chicago Bulls": "Chicago",
    "Cleveland Cavaliers": "Cleveland",
    "Dallas Mavericks": "Dallas",
    "Denver Nuggets": "Denver",
    "Detroit Pistons": "Detroit",
    "Golden State Warriors": "Golden State",
    "Houston Rockets": "Houston",
    "Indiana Pacers": "Indiana",
    "Los Angeles Clippers": "LA Clippers",
    "Los Angeles Lakers": "LA Lakers",
    "Memphis Grizzlies": "Memphis",
    "Miami Heat": "Miami",
    "Milwaukee Bucks": "Milwaukee",
    "Minnesota Timberwolves": "Minnesota",
    "New Orleans Pelicans": "New Orleans",
    "New York Knicks": "New York",
    "Oklahoma City Thunder": "Oklahoma City",
    "Orlando Magic": "Orlando",
    "Philadelphia 76ers": "Philadelphia",
    "Phoenix Suns": "Phoenix",
    "Portland Trail Blazers": "Portland",
    "Sacramento Kings": "Sacramento",
    "San Antonio Spurs": "San Antonio",
    "Toronto Raptors": "Toronto",
    "Utah Jazz": "Utah",
    "Washington Wizards": "Washington",
}

# NBA API abbreviations → oddsData short names
ABBREV_TO_ODDS_NAME = {v: k for k, v in TEAM_NAME_TO_ABBREV.items()}


def decimal_to_american(decimal_odds: float) -> float:
    """Convert decimal odds to American odds."""
    if pd.isna(decimal_odds) or decimal_odds <= 1.0:
        return np.nan
    if decimal_odds >= 2.0:
        return round((decimal_odds - 1) * 100)
    else:
        return round(-100 / (decimal_odds - 1))


def _load_gap_games() -> pd.DataFrame:
    """
    Load dual_sided_2014_2025.csv for the gap period (after oddsData ends).

    Only takes games from Jan 17 2023 through Oct 21 2024 (just before the
    2024-25 regular season starts). These games have scores but NO odds —
    they exist purely to maintain rolling feature continuity.

    Returns DataFrame in the same format as load_odds_data():
        game_date, home_team, away_team, home_score, away_score,
        home_ml, away_ml, home_ml_decimal, away_ml_decimal,
        home_implied_prob, away_implied_prob, spread, total,
        secondHalfTotal, home_win
    """
    path = DATA_DIR / "dual_sided_2014_2025.csv"
    df = pd.read_csv(path)

    # Filter to gap period only (after oddsData ends, before oddsportal starts)
    df["game_date"] = pd.to_datetime(df["GAME_DATE_home"])
    df = df[(df["game_date"] > "2023-01-16") & (df["game_date"] < "2024-10-22")].copy()

    if len(df) == 0:
        return pd.DataFrame()

    # Map NBA API abbreviations to oddsData short names, then to abbrevs
    df["home_team"] = df["TEAM_ABBREVIATION_home"]
    df["away_team"] = df["TEAM_ABBREVIATION_away"]

    result = pd.DataFrame({
        "game_date": df["game_date"],
        "home_team": df["home_team"],
        "away_team": df["away_team"],
        "home_score": df["PTS_home"].astype(float),
        "away_score": df["PTS_away"].astype(float),
        "home_ml": np.nan,
        "away_ml": np.nan,
        "home_ml_decimal": np.nan,
        "away_ml_decimal": np.nan,
        "home_implied_prob": np.nan,
        "away_implied_prob": np.nan,
        "spread": np.nan,
        "total": np.nan,
        "secondHalfTotal": np.nan,
        "home_win": (df["PTS_home"].astype(float) > df["PTS_away"].astype(float)).astype(int),
    })

    result = result.dropna(subset=["home_team", "away_team"])
    result = result.drop_duplicates(subset=["game_date", "home_team", "away_team"], keep="first")
    result = result.sort_values("game_date").reset_index(drop=True)

    return result


def _load_oddsportal_games() -> pd.DataFrame:
    """
    Load oddsportal_ml_2024_2025.csv for the 2024-25 regular season.

    Parses dates, splits scores, converts decimal odds to American,
    and filters to regular season only (Oct 22 - Apr 13).

    Returns DataFrame in the same format as load_odds_data().
    """
    path = DATA_DIR / "oddsportal_ml_2024_2025.csv"
    df = pd.read_csv(path)

    # Parse dates: "22 Jun 2025" → datetime
    df["game_date"] = pd.to_datetime(df["Date"], format="%d %b %Y")

    # Filter to regular season only (Oct 22, 2024 - Apr 13, 2025)
    df = df[(df["game_date"] >= "2024-10-22") & (df["game_date"] <= "2025-04-13")].copy()

    if len(df) == 0:
        return pd.DataFrame()

    # Split scores: "103-91" → home_score=103, away_score=91
    # Some entries use en-dash (–) instead of hyphen (-), normalize first
    df["Score"] = df["Score"].str.replace("–", "-", regex=False)
    scores = df["Score"].str.split("-", expand=True)
    df["home_score"] = scores[0].astype(float)
    df["away_score"] = scores[1].astype(float)

    # Map team names: full names → oddsData short names → abbreviations
    df["home_name"] = df["Home Team"].map(ODDSPORTAL_TO_ODDS_NAME)
    df["away_name"] = df["Away Team"].map(ODDSPORTAL_TO_ODDS_NAME)

    # Convert to abbreviations (same format as load_odds_data)
    df["home_team"] = df["home_name"].map(TEAM_NAME_TO_ABBREV)
    df["away_team"] = df["away_name"].map(TEAM_NAME_TO_ABBREV)

    # Check for unmapped teams
    unmapped_home = df[df["home_team"].isna()]["Home Team"].unique()
    unmapped_away = df[df["away_team"].isna()]["Away Team"].unique()
    if len(unmapped_home) > 0:
        print(f"  WARNING: Unmapped home teams: {unmapped_home}")
    if len(unmapped_away) > 0:
        print(f"  WARNING: Unmapped away teams: {unmapped_away}")

    # Convert decimal odds to American odds
    df["home_ml"] = df["Avg_Home"].apply(decimal_to_american).astype(float)
    df["away_ml"] = df["Avg_Away"].apply(decimal_to_american).astype(float)

    # Also store decimal and implied prob
    df["home_ml_decimal"] = df["Avg_Home"].astype(float)
    df["away_ml_decimal"] = df["Avg_Away"].astype(float)
    df["home_implied_prob"] = df["home_ml"].apply(american_to_implied_prob)
    df["away_implied_prob"] = df["away_ml"].apply(american_to_implied_prob)

    result = pd.DataFrame({
        "game_date": df["game_date"],
        "home_team": df["home_team"],
        "away_team": df["away_team"],
        "home_score": df["home_score"],
        "away_score": df["away_score"],
        "home_ml": df["home_ml"],
        "away_ml": df["away_ml"],
        "home_ml_decimal": df["home_ml_decimal"],
        "away_ml_decimal": df["away_ml_decimal"],
        "home_implied_prob": df["home_implied_prob"],
        "away_implied_prob": df["away_implied_prob"],
        "spread": np.nan,
        "total": np.nan,
        "secondHalfTotal": np.nan,
        "home_win": (df["home_score"] > df["away_score"]).astype(int),
    })

    result = result.dropna(subset=["home_team", "away_team"])
    result = result.drop_duplicates(subset=["game_date", "home_team", "away_team"], keep="first")
    result = result.sort_values("game_date").reset_index(drop=True)

    return result


def build_extended_dataset() -> pd.DataFrame:
    """
    Build the combined dataset from all three sources.

    Returns a DataFrame in the same format as load_odds_data() with games
    from 2007 through Apr 2025, sorted chronologically.

    Sources:
    1. oddsData.csv: 2007-10-30 to 2023-01-16 (full odds)
    2. dual_sided gap: 2023-01-17 to 2024-10-21 (scores only, no odds)
    3. oddsportal: 2024-10-22 to 2025-04-13 (moneyline odds only)
    """
    print("=" * 60)
    print("BUILDING EXTENDED DATASET")
    print("=" * 60)

    # Source 1: Primary data
    print("\n[1/3] Loading oddsData.csv...")
    odds_df = load_odds_data()
    print(f"  {len(odds_df)} games ({odds_df['game_date'].min().date()} to {odds_df['game_date'].max().date()})")

    # Source 2: Gap period (scores only)
    print("\n[2/3] Loading gap period from dual_sided_2014_2025.csv...")
    gap_df = _load_gap_games()
    print(f"  {len(gap_df)} games ({gap_df['game_date'].min().date()} to {gap_df['game_date'].max().date()})")
    print(f"  (No odds — used for rolling feature continuity only)")

    # Source 3: 2024-25 season with ML odds
    print("\n[3/3] Loading 2024-25 season from oddsportal_ml_2024_2025.csv...")
    op_df = _load_oddsportal_games()
    print(f"  {len(op_df)} games ({op_df['game_date'].min().date()} to {op_df['game_date'].max().date()})")
    games_with_odds = op_df["home_ml"].notna().sum()
    print(f"  {games_with_odds} games with moneyline odds")

    # Concatenate
    print("\nConcatenating and deduplicating...")
    combined = pd.concat([odds_df, gap_df, op_df], ignore_index=True)

    # Deduplicate by (game_date, home_team, away_team), keeping first (oddsData priority)
    before_dedup = len(combined)
    combined = combined.drop_duplicates(
        subset=["game_date", "home_team", "away_team"], keep="first"
    )
    combined = combined.sort_values("game_date").reset_index(drop=True)
    dropped = before_dedup - len(combined)
    print(f"  Dropped {dropped} duplicate games")

    print(f"\nCombined dataset: {len(combined)} games")
    print(f"  Date range: {combined['game_date'].min().date()} to {combined['game_date'].max().date()}")
    print(f"  Games with ML odds: {combined['home_ml'].notna().sum()}")
    print(f"  Games without ML odds (gap): {combined['home_ml'].isna().sum()}")

    return combined


def get_extended_splits(dataset: pd.DataFrame) -> dict:
    """
    Split the dataset using original splits PLUS a new extended_holdout split.

    Returns dict with keys: train, validate, calibrate, holdout, extended_holdout
    The first four are identical to the original pipeline.
    extended_holdout covers the 2024-25 regular season (Oct 22, 2024 - Apr 13, 2025).
    """
    splits = {}
    for name, bounds in SPLITS.items():
        mask = (dataset["game_date"] >= bounds["start"]) & (dataset["game_date"] <= bounds["end"])
        splits[name] = dataset[mask].copy()

    # Add extended holdout: 2024-25 regular season
    ext_bounds = {"start": "2024-10-22", "end": "2025-04-13"}
    ext_mask = (
        (dataset["game_date"] >= ext_bounds["start"])
        & (dataset["game_date"] <= ext_bounds["end"])
    )
    splits["extended_holdout"] = dataset[ext_mask].copy()

    return splits


def build_extended_ml_dataset() -> pd.DataFrame:
    """
    Build the complete ML dataset with rolling features and sub-agent features,
    using the extended data sources.

    This mirrors loader.build_dataset() but uses build_extended_dataset()
    instead of load_odds_data().
    """
    import gc
    from src.features.registry import compute_all_features

    print("\nBuilding team log...")
    games = build_extended_dataset()
    team_log_raw = build_team_log(games)

    print("Computing rolling features...")
    team_log = enrich_team_log(team_log_raw)
    feature_col_names = get_team_feature_columns(team_log)
    team_features = team_log[feature_col_names].copy()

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

    # Differential features
    for window in ROLLING_WINDOWS:
        for col in ["pts_for", "pts_against", "margin", "win", "total_pts"]:
            h_col = f"h_{col}_roll{window}"
            a_col = f"a_{col}_roll{window}"
            if h_col in dataset.columns and a_col in dataset.columns:
                dataset[f"diff_{col}_roll{window}"] = dataset[h_col] - dataset[a_col]

    # Rest advantage
    dataset["rest_advantage"] = dataset["h_rest_days"].fillna(3) - dataset["a_rest_days"].fillna(3)
    dataset["both_b2b"] = dataset["h_is_b2b"].fillna(0) * dataset["a_is_b2b"].fillna(0)

    del team_features, home_feats, away_feats
    gc.collect()

    # Sub-agent features
    print("Running sub-agents...")
    dataset = compute_all_features(dataset, team_log)

    del team_log
    gc.collect()

    # Drop rows without enough rolling data
    dataset = dataset.dropna(subset=[f"h_pts_for_roll{ROLLING_WINDOWS[-1]}",
                                      f"a_pts_for_roll{ROLLING_WINDOWS[-1]}"])

    # Downcast float64 -> float32
    float_cols = dataset.select_dtypes(include=["float64"]).columns
    dataset[float_cols] = dataset[float_cols].astype(np.float32)

    print(f"  {len(dataset)} games with complete features")
    return dataset


if __name__ == "__main__":
    # Build the raw combined dataset
    combined = build_extended_dataset()

    # Summary by source
    print("\n" + "=" * 60)
    print("SUMMARY BY SOURCE")
    print("=" * 60)

    odds_end = pd.Timestamp("2023-01-16")
    gap_end = pd.Timestamp("2024-10-21")

    source_odds = combined[combined["game_date"] <= odds_end]
    source_gap = combined[(combined["game_date"] > odds_end) & (combined["game_date"] <= gap_end)]
    source_op = combined[combined["game_date"] > gap_end]

    print(f"  oddsData.csv:     {len(source_odds):>6} games  ({source_odds['game_date'].min().date()} to {source_odds['game_date'].max().date()})")
    print(f"  dual_sided (gap): {len(source_gap):>6} games  ({source_gap['game_date'].min().date()} to {source_gap['game_date'].max().date()})")
    print(f"  oddsportal (new): {len(source_op):>6} games  ({source_op['game_date'].min().date()} to {source_op['game_date'].max().date()})")
    print(f"  {'─' * 50}")
    print(f"  TOTAL:            {len(combined):>6} games")

    # Build the full ML dataset with features
    print("\n" + "=" * 60)
    print("BUILDING FULL ML DATASET WITH FEATURES")
    print("=" * 60)
    ml_dataset = build_extended_ml_dataset()

    # Split and print counts
    print("\n" + "=" * 60)
    print("SPLITS")
    print("=" * 60)
    splits = get_extended_splits(ml_dataset)
    for name, split_df in splits.items():
        has_odds = split_df["home_ml"].notna().sum() if "home_ml" in split_df.columns else 0
        date_min = split_df["game_date"].min().date() if len(split_df) > 0 else "N/A"
        date_max = split_df["game_date"].max().date() if len(split_df) > 0 else "N/A"
        print(f"  {name:>20}: {len(split_df):>6} games  ({date_min} to {date_max})  [odds: {has_odds}]")

    # Extended holdout detail
    ext = splits.get("extended_holdout", pd.DataFrame())
    if len(ext) > 0:
        print(f"\nExtended holdout detail:")
        print(f"  Total games:          {len(ext)}")
        print(f"  Games with ML odds:   {ext['home_ml'].notna().sum()}")
        print(f"  Games without ML odds: {ext['home_ml'].isna().sum()}")
        print(f"  Home win rate:        {ext['home_win'].mean():.3f}")
