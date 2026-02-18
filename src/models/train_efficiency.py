"""
Phase 6: Train model using advanced efficiency metrics (ORTG, DRTG, NRtg,
Four Factors, TS%, pace) computed from dual_sided box scores.

Tests two questions:
  1. Odds-free: do efficiency metrics alone predict winners better than 50%?
     (Phase 4f showed raw stats fail — do efficiency metrics do better?)
  2. Combined: do efficiency metrics + market odds beat the v4 model?
     (v4 baseline: 0.6362 log loss, 64.3% acc on holdout)

Data:
  - dual_sided_2014_2025.csv: box scores 2015-2023 (efficiency features)
  - oddsData.csv: odds 2007-2023 (labels + market features)
  - Overlap for training: 2015-2023 (~8 years)

Splits (adjusted for data availability):
  - Train:     2015-10-01 to 2020-09-30 (~5 seasons)
  - Validate:  2020-10-01 to 2021-09-30 (1 season)
  - Calibrate: 2021-10-01 to 2022-09-30 (1 season)
  - Holdout:   2022-10-01 to 2023-09-30 (1 season — same as v4)
"""
import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, accuracy_score, brier_score_loss
from sklearn.preprocessing import StandardScaler

from src.config import DATA_DIR, MODELS_DIR
from src.data.loader import load_odds_data, american_to_decimal, american_to_implied_prob
from src.features.efficiency import build_efficiency_features


SPLITS = {
    "train":     ("2015-10-01", "2020-09-30"),
    "validate":  ("2020-10-01", "2021-09-30"),
    "calibrate": ("2021-10-01", "2022-09-30"),
    "holdout":   ("2022-10-01", "2023-09-30"),
}

XGB_PARAMS = {
    "n_estimators": 500,
    "max_depth": 3,
    "learning_rate": 0.12,
    "gamma": 2.75,
    "min_child_weight": 9,
    "subsample": 0.73,
    "colsample_bytree": 0.8,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": -1,
}


def build_merged_dataset() -> pd.DataFrame:
    """
    Load efficiency features + odds data, merge on date + teams.
    Returns one row per game for the overlap period (2015-2023).
    """
    print("Building efficiency features from box scores...")
    eff = build_efficiency_features()
    print(f"  {len(eff)} games with efficiency features")

    print("Loading odds data...")
    odds = load_odds_data()
    print(f"  {len(odds)} games with odds")

    # Merge on game_date + home_team + away_team
    odds["game_date"] = pd.to_datetime(odds["game_date"])
    eff["game_date"] = pd.to_datetime(eff["game_date"])

    merged = odds.merge(eff, on=["game_date", "home_team", "away_team"], how="inner")
    print(f"  {len(merged)} games after merge (overlap period)")
    print(f"  Date range: {merged['game_date'].min().date()} to {merged['game_date'].max().date()}")

    # Drop rows without enough rolling history
    eff_roll_cols = [c for c in merged.columns if "_roll10" in c and ("ORTG" in c or "NRtg" in c)]
    merged = merged.dropna(subset=eff_roll_cols)
    print(f"  {len(merged)} games after dropping warmup rows")

    return merged


def get_feature_sets(df: pd.DataFrame):
    """Return two feature sets: odds-free and combined."""
    eff_cols = [c for c in df.columns if any(
        m in c for m in ["ORTG", "DRTG", "NRtg", "eFG", "TOV_pct", "OREB_pct", "FT_rate", "TS", "pace"]
    )]
    market_cols = [
        "home_ml_decimal", "away_ml_decimal",
        "home_implied_prob", "away_implied_prob",
        "spread",
    ]
    market_cols = [c for c in market_cols if c in df.columns]

    return {
        "odds_free":  eff_cols,
        "combined":   eff_cols + market_cols,
        "market_only": market_cols,
    }


def evaluate_model(name, model, X_holdout, y_holdout, platt_scaler=None):
    """Print standard evaluation metrics."""
    raw_probs = model.predict_proba(X_holdout)[:, 1]
    if platt_scaler is not None:
        cal_probs = platt_scaler.predict_proba(raw_probs.reshape(-1, 1))[:, 1]
    else:
        cal_probs = raw_probs

    preds = (raw_probs >= 0.5).astype(int)
    acc = accuracy_score(y_holdout, preds)
    ll = log_loss(y_holdout, raw_probs)
    bs = brier_score_loss(y_holdout, raw_probs)

    # Calibration: bucket predictions into deciles
    bins = np.linspace(0, 1, 11)
    bin_indices = np.digitize(raw_probs, bins) - 1
    cal_errors = []
    for i in range(10):
        mask = bin_indices == i
        if mask.sum() >= 5:
            cal_errors.append(abs(raw_probs[mask].mean() - y_holdout[mask].mean()))
    avg_cal_err = np.mean(cal_errors) if cal_errors else np.nan

    print(f"\n{'='*50}")
    print(f"  Model: {name}")
    print(f"{'='*50}")
    print(f"  Accuracy:       {acc:.4f}  ({acc*100:.1f}%)")
    print(f"  Log loss:       {ll:.4f}")
    print(f"  Brier score:    {bs:.4f}")
    print(f"  Cal error (avg): {avg_cal_err:.4f}")
    print(f"  N games:        {len(y_holdout)}")

    return {"acc": acc, "log_loss": ll, "brier": bs, "cal_err": avg_cal_err}


def train_and_evaluate(df: pd.DataFrame, feature_set_name: str, features: list):
    """Train XGBoost on a feature set, evaluate on holdout."""
    splits = {}
    for split_name, (start, end) in SPLITS.items():
        mask = (df["game_date"] >= start) & (df["game_date"] <= end)
        splits[split_name] = df[mask].copy()
        print(f"  {split_name}: {mask.sum()} games")

    X_train = splits["train"][features].fillna(0)
    y_train = splits["train"]["home_win"]
    X_val   = splits["validate"][features].fillna(0)
    y_val   = splits["validate"]["home_win"]
    X_cal   = splits["calibrate"][features].fillna(0)
    y_cal   = splits["calibrate"]["home_win"]
    X_hold  = splits["holdout"][features].fillna(0)
    y_hold  = splits["holdout"]["home_win"]

    print(f"\nTraining {feature_set_name} model ({len(features)} features)...")
    model = XGBClassifier(**XGB_PARAMS)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    # Platt calibration
    cal_probs = model.predict_proba(X_cal)[:, 1].reshape(-1, 1)
    platt = LogisticRegression(C=1.0)
    platt.fit(cal_probs, y_cal)

    return evaluate_model(feature_set_name, model, X_hold, y_hold, platt), model, platt


def market_baseline(df: pd.DataFrame):
    """Evaluate market implied probability as a baseline predictor."""
    mask = (df["game_date"] >= SPLITS["holdout"][0]) & (df["game_date"] <= SPLITS["holdout"][1])
    holdout = df[mask].copy()

    probs = holdout["home_implied_prob"].values
    y = holdout["home_win"].values

    preds = (probs >= 0.5).astype(int)
    acc = accuracy_score(y, preds)
    ll = log_loss(y, np.clip(probs, 0.01, 0.99))
    bs = brier_score_loss(y, probs)

    print(f"\n{'='*50}")
    print(f"  Baseline: Market implied probability")
    print(f"{'='*50}")
    print(f"  Accuracy:    {acc:.4f}  ({acc*100:.1f}%)")
    print(f"  Log loss:    {ll:.4f}")
    print(f"  Brier:       {bs:.4f}")
    print(f"  N games:     {len(y)}")

    return {"acc": acc, "log_loss": ll, "brier": bs}


def main():
    print("=" * 60)
    print("Phase 6: Advanced Efficiency Metrics")
    print("=" * 60)

    df = build_merged_dataset()
    feature_sets = get_feature_sets(df)

    print("\n--- Split sizes ---")
    results = {}

    # Market baseline (no model needed)
    results["market_baseline"] = market_baseline(df)

    # Odds-free: efficiency only
    print("\n--- Odds-free model ---")
    results["odds_free"], *_ = train_and_evaluate(df, "odds_free", feature_sets["odds_free"])

    # Combined: efficiency + market odds
    print("\n--- Combined model ---")
    results["combined"], *_ = train_and_evaluate(df, "combined", feature_sets["combined"])

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY (holdout set)")
    print("=" * 60)
    print(f"{'Model':<20} {'Accuracy':>10} {'Log Loss':>10} {'Brier':>10}")
    print("-" * 55)
    ref_ll = 0.6362  # v4 baseline
    for name, res in results.items():
        marker = " ← v4 baseline" if name == "market_only" else ""
        print(f"{name:<20} {res['acc']:>10.4f} {res['log_loss']:>10.4f} {res['brier']:>10.4f}")
    print(f"\nv4 reference:         {'':>10} {ref_ll:>10.4f}")
    print("\nConclusion:")
    eff_ll = results.get("odds_free", {}).get("log_loss", 999)
    comb_ll = results.get("combined", {}).get("log_loss", 999)
    market_ll = results.get("market_baseline", {}).get("log_loss", 999)
    if eff_ll < market_ll:
        print("  ✓ Efficiency metrics beat market baseline (odds-free) — real signal found!")
    else:
        print("  ✗ Efficiency metrics alone cannot beat market implied probability")
    if comb_ll < ref_ll:
        print(f"  ✓ Combined model beats v4 ({comb_ll:.4f} < {ref_ll:.4f}) — improvement!")
    else:
        print(f"  ✗ Combined model does not beat v4 ({comb_ll:.4f} >= {ref_ll:.4f})")


if __name__ == "__main__":
    main()
