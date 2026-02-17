"""
Evaluate the saved XGBoost model on both original and extended holdout sets.

Loads the saved model artifact, builds the extended dataset (which includes
2024-25 season data from oddsportal), and runs full evaluation + betting
strategy analysis on both holdout periods for comparison.

Usage:
    _venv/bin/python3 src/models/evaluate_extended.py
    _venv/bin/python3 src/models/evaluate_extended.py v3    # specify version
"""
import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config import MODELS_DIR
from src.data.extend_holdout import build_extended_ml_dataset, get_extended_splits
from src.models.evaluate import print_evaluation, compare_models
from src.betting.strategy import print_strategy_report


def load_model(version="v3"):
    """Load a saved model artifact from disk."""
    model_path = MODELS_DIR / f"moneyline_xgb_{version}.pkl"
    print(f"Loading model from {model_path}")
    with open(model_path, "rb") as f:
        artifact = pickle.load(f)
    print(f"  Model version: {artifact.get('model_version', 'unknown')}")
    print(f"  Calibration method: {artifact['calibration_method']}")
    print(f"  Features: {len(artifact['feature_cols'])}")
    print(f"  Training period: {artifact['train_date_range'][0].date()} to {artifact['train_date_range'][1].date()}")
    return artifact


def get_calibrated_probs(artifact, X):
    """
    Generate calibrated probabilities using the model artifact.

    Handles raw, platt, and isotonic calibration methods.
    """
    raw_model = artifact["raw_model"]
    cal_method = artifact["calibration_method"]
    calibrator = artifact["calibrator"]

    raw_probs = raw_model.predict_proba(X)[:, 1]

    if cal_method == "platt":
        return calibrator.predict_proba(raw_probs.reshape(-1, 1))[:, 1]
    elif cal_method == "isotonic":
        return calibrator.predict(raw_probs)
    else:
        return raw_probs


def analyze_missing_features(split_df, feature_cols, split_name):
    """Report which features have NaN values and how many."""
    print(f"\n{'='*60}")
    print(f"  FEATURE AVAILABILITY: {split_name}")
    print(f"{'='*60}")

    nan_report = []
    for col in feature_cols:
        if col in split_df.columns:
            n_nan = split_df[col].isna().sum()
            if n_nan > 0:
                pct = n_nan / len(split_df) * 100
                nan_report.append((col, n_nan, pct))
        else:
            nan_report.append((col, len(split_df), 100.0))

    if nan_report:
        print(f"  {len(nan_report)} of {len(feature_cols)} features have NaN values:")
        print(f"  {'Feature':<35} {'NaN Count':>10} {'NaN %':>8}")
        print(f"  {'-'*55}")
        for col, count, pct in sorted(nan_report, key=lambda x: -x[1]):
            print(f"  {col:<35} {count:>10} {pct:>7.1f}%")
    else:
        print(f"  All {len(feature_cols)} features complete (no NaN values)")

    return nan_report


def evaluate_split(artifact, split_df, split_name):
    """
    Evaluate model on a given split.

    Filters to games with moneyline odds, handles missing features,
    runs model evaluation and betting strategy.

    Returns evaluation metrics dict.
    """
    feature_cols = artifact["feature_cols"]

    print(f"\n{'#'*65}")
    print(f"  EVALUATING: {split_name}")
    print(f"  Total games in split: {len(split_df)}")
    print(f"{'#'*65}")

    # Filter to games with moneyline odds
    has_odds = split_df["home_ml_decimal"].notna()
    eval_df = split_df[has_odds].copy()
    print(f"  Games with moneyline odds: {len(eval_df)} (dropped {(~has_odds).sum()} without odds)")

    if len(eval_df) == 0:
        print("  NO GAMES WITH ODDS — skipping evaluation")
        return None

    # Report missing features
    nan_report = analyze_missing_features(eval_df, feature_cols, split_name)

    # Extract features — fill NaN with 0 for features the model expects
    # (spread-based features may be NaN for oddsportal data which lacks spread info)
    X = eval_df[feature_cols].copy()
    nan_filled = X.isna().sum().sum()
    X = X.fillna(0).values
    if nan_filled > 0:
        print(f"\n  Filled {nan_filled} total NaN values with 0 for prediction")

    y = eval_df["home_win"].values

    # Generate calibrated predictions
    probs = get_calibrated_probs(artifact, X)

    # Model quality evaluation
    metrics = print_evaluation(y, probs, split_name)

    # Betting strategy evaluation
    eval_df["pred_prob"] = probs
    print_strategy_report(eval_df, split_name)

    return metrics


def main():
    # Accept version from CLI args
    version = sys.argv[1] if len(sys.argv) > 1 else "v3"

    print("=" * 65)
    print(f"  EXTENDED HOLDOUT EVALUATION")
    print(f"  Comparing {version} model on original (2022-23) vs extended (2024-25)")
    print("=" * 65)

    # 1. Load model
    print("\n--- Loading Model ---")
    artifact = load_model(version)
    feature_cols = artifact["feature_cols"]
    print(f"\n  Model features ({len(feature_cols)}):")
    for f in feature_cols:
        print(f"    - {f}")

    # 2. Build extended dataset and splits
    print("\n--- Building Extended Dataset ---")
    dataset = build_extended_ml_dataset()
    splits = get_extended_splits(dataset)

    print(f"\n--- Split Sizes ---")
    for name, split_df in splits.items():
        has_odds = split_df["home_ml_decimal"].notna().sum() if len(split_df) > 0 else 0
        print(f"  {name:>20}: {len(split_df):>6} games  (with odds: {has_odds})")

    # 3. Evaluate on original holdout (2022-23)
    original_metrics = evaluate_split(artifact, splits["holdout"], "Original Holdout (2022-23)")

    # 4. Evaluate on extended holdout (2024-25)
    extended_metrics = evaluate_split(artifact, splits["extended_holdout"], "Extended Holdout (2024-25)")

    # 5. Side-by-side comparison
    all_results = []
    if original_metrics:
        all_results.append(original_metrics)
    if extended_metrics:
        all_results.append(extended_metrics)

    if len(all_results) >= 2:
        compare_models(all_results)

    # Summary
    print(f"\n{'='*65}")
    print(f"  SUMMARY")
    print(f"{'='*65}")
    if original_metrics and extended_metrics:
        print(f"  {'Metric':<20} {'Original (22-23)':>18} {'Extended (24-25)':>18} {'Delta':>10}")
        print(f"  {'-'*68}")
        for metric in ["accuracy", "log_loss", "brier"]:
            orig_val = original_metrics[metric]
            ext_val = extended_metrics[metric]
            delta = ext_val - orig_val
            sign = "+" if delta > 0 else ""
            # For accuracy, higher is better; for log_loss/brier, lower is better
            print(f"  {metric:<20} {orig_val:>18.4f} {ext_val:>18.4f} {sign}{delta:>9.4f}")
    print()


if __name__ == "__main__":
    main()
