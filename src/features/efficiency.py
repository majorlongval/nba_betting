"""
Advanced efficiency metrics from box scores.

Computes pace-adjusted efficiency ratings from dual_sided_2014_2025.csv:
  - Possessions (Oliver formula): FGA + 0.44*FTA - OREB + TOV
  - ORTG: points scored per 100 possessions
  - DRTG: points allowed per 100 possessions
  - NRtg: ORTG - DRTG (net rating)
  - eFG%: effective field goal % (accounts for 3-pointers)
  - TOV%: turnover % (turnovers per possession)
  - OREB%: offensive rebound % (team OREB / (team OREB + opp DREB))
  - FT_rate: free throw rate (FTA / FGA)
  - TS%: true shooting % (accounts for 3s and FTs)
  - pace: possessions per 48 minutes

Rolling 5-game and 10-game averages with .shift(1) to prevent leakage.
Output: one row per game with h_*/a_*/diff_* efficiency feature columns.
"""
import sys
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.config import DATA_DIR, ROLLING_WINDOWS


# Efficiency metrics to roll
EFF_COLS = ["ORTG", "DRTG", "NRtg", "eFG", "TOV_pct", "OREB_pct", "FT_rate", "TS", "pace"]


def _compute_game_efficiency(df: pd.DataFrame) -> pd.DataFrame:
    """
    Given dual_sided DataFrame, compute per-game efficiency metrics
    for both home and away teams. Returns a team-game log with one
    row per team per game.
    """
    d = df.copy()

    # Possessions (Oliver formula) — per team per game
    d["poss_home"] = d["FGA_home"] + 0.44 * d["FTA_home"] - d["OREB_home"] + d["TOV_home"]
    d["poss_away"] = d["FGA_away"] + 0.44 * d["FTA_away"] - d["OREB_away"] + d["TOV_away"]

    # Clip to avoid divide-by-zero on malformed rows
    d["poss_home"] = d["poss_home"].clip(lower=1)
    d["poss_away"] = d["poss_away"].clip(lower=1)
    d["FGA_home"] = d["FGA_home"].clip(lower=1)
    d["FGA_away"] = d["FGA_away"].clip(lower=1)

    game_date = pd.to_datetime(d["GAME_DATE_home"], format="mixed")

    # --- Home team metrics ---
    home = pd.DataFrame({
        "game_date":  game_date,
        "team":       d["TEAM_ABBREVIATION_home"],
        "opp":        d["TEAM_ABBREVIATION_away"],
        "is_home":    1,
        "ORTG":       100 * d["PTS_home"] / d["poss_home"],
        "DRTG":       100 * d["PTS_away"] / d["poss_away"],
        "NRtg":       100 * d["PTS_home"] / d["poss_home"] - 100 * d["PTS_away"] / d["poss_away"],
        "eFG":        (d["FGM_home"] + 0.5 * d["FG3M_home"]) / d["FGA_home"],
        "TOV_pct":    d["TOV_home"] / (d["FGA_home"] + 0.44 * d["FTA_home"] + d["TOV_home"]),
        "OREB_pct":   d["OREB_home"] / (d["OREB_home"] + d["DREB_away"]).clip(lower=1),
        "FT_rate":    d["FTA_home"] / d["FGA_home"],
        "TS":         d["PTS_home"] / (2 * (d["FGA_home"] + 0.44 * d["FTA_home"]).clip(lower=1)),
        "pace":       48 * (d["poss_home"] + d["poss_away"]) / 2 / (d["MIN_home"].clip(lower=1)),
    })

    # --- Away team metrics ---
    away = pd.DataFrame({
        "game_date":  game_date,
        "team":       d["TEAM_ABBREVIATION_away"],
        "opp":        d["TEAM_ABBREVIATION_home"],
        "is_home":    0,
        "ORTG":       100 * d["PTS_away"] / d["poss_away"],
        "DRTG":       100 * d["PTS_home"] / d["poss_home"],
        "NRtg":       100 * d["PTS_away"] / d["poss_away"] - 100 * d["PTS_home"] / d["poss_home"],
        "eFG":        (d["FGM_away"] + 0.5 * d["FG3M_away"]) / d["FGA_away"],
        "TOV_pct":    d["TOV_away"] / (d["FGA_away"] + 0.44 * d["FTA_away"] + d["TOV_away"]),
        "OREB_pct":   d["OREB_away"] / (d["OREB_away"] + d["DREB_home"]).clip(lower=1),
        "FT_rate":    d["FTA_away"] / d["FGA_away"],
        "TS":         d["PTS_away"] / (2 * (d["FGA_away"] + 0.44 * d["FTA_away"]).clip(lower=1)),
        "pace":       48 * (d["poss_home"] + d["poss_away"]) / 2 / (d["MIN_away"].clip(lower=1)),
    })

    team_log = pd.concat([home, away], ignore_index=True)
    team_log = team_log.sort_values(["team", "game_date"]).reset_index(drop=True)
    team_log = team_log.drop_duplicates(subset=["team", "game_date"], keep="first")

    return team_log


def _add_rolling_features(team_log: pd.DataFrame) -> pd.DataFrame:
    """
    Add rolling efficiency averages with .shift(1) to prevent leakage.
    Windows from config.ROLLING_WINDOWS (default [5, 10]).
    """
    df = team_log.copy()

    for window in ROLLING_WINDOWS:
        for col in EFF_COLS:
            feat_name = f"{col}_roll{window}"
            df[feat_name] = (
                df.groupby("team")[col]
                .transform(lambda x, w=window: x.shift(1).rolling(w, min_periods=3).mean())
            )

    return df


def build_efficiency_features() -> pd.DataFrame:
    """
    Load dual_sided box scores, compute efficiency metrics, roll them,
    and return a game-level DataFrame with h_*/a_*/diff_* columns.

    Join key: game_date + home_team + away_team (abbreviations, e.g. 'GSW', 'LAL').
    """
    path = DATA_DIR / "dual_sided_2014_2025.csv"
    raw = pd.read_csv(path)

    # Compute per-game per-team metrics
    team_log = _compute_game_efficiency(raw)

    # Add rolling averages
    team_log = _add_rolling_features(team_log)

    # Build list of rolling feature column names
    roll_cols = [f"{col}_roll{w}" for col in EFF_COLS for w in ROLLING_WINDOWS]

    # Pivot back to game level: one row per game (home perspective)
    # We use home team as the anchor — join away features separately
    home_log = team_log[team_log["is_home"] == 1][["game_date", "team", "opp"] + roll_cols].copy()
    away_log = team_log[team_log["is_home"] == 0][["game_date", "team", "opp"] + roll_cols].copy()

    # Prefix columns
    home_log = home_log.rename(columns={col: f"h_{col}" for col in roll_cols})
    away_log = away_log.rename(columns={col: f"a_{col}" for col in roll_cols})

    # Merge on game_date + teams
    game_feats = home_log.merge(
        away_log,
        left_on=["game_date", "team", "opp"],
        right_on=["game_date", "opp", "team"],
        suffixes=("", "_drop"),
    )
    # Drop _drop suffix columns, then rename join keys
    game_feats = game_feats[[c for c in game_feats.columns if not c.endswith("_drop")]]
    game_feats = game_feats.rename(columns={"team": "home_team", "opp": "away_team"})

    # Differential features (home - away)
    h_roll_cols = [f"h_{col}_roll{w}" for col in EFF_COLS for w in ROLLING_WINDOWS]
    a_roll_cols = [f"a_{col}_roll{w}" for col in EFF_COLS for w in ROLLING_WINDOWS]
    for h_col, a_col in zip(h_roll_cols, a_roll_cols):
        metric = h_col[2:]  # strip "h_"
        diff_col = f"diff_{metric}"
        game_feats[diff_col] = game_feats[h_col] - game_feats[a_col]

    game_feats = game_feats.sort_values("game_date").reset_index(drop=True)
    return game_feats


if __name__ == "__main__":
    print("Building efficiency features...")
    feats = build_efficiency_features()
    print(f"  {len(feats)} games")
    print(f"  Date range: {feats['game_date'].min().date()} to {feats['game_date'].max().date()}")
    print(f"  Columns: {len(feats.columns)}")
    print("\nSample (first row, NRtg columns):")
    nrtg_cols = [c for c in feats.columns if "NRtg" in c]
    print(feats[["game_date", "home_team", "away_team"] + nrtg_cols].head(3).to_string())
    print("\nNull counts in key features:")
    key = [c for c in feats.columns if "_roll10" in c]
    print(feats[key].isnull().sum().to_string())
