"""
Train model WITHOUT spread-dependent features for cross-holdout validation.

The v4 model uses 15 RFECV-selected features, but 4 depend on spread/total
data that the extended holdout (oddsportal) lacks:
  - spread_pred_vs_line
  - ml_vs_spread_gap
  - ml_vs_spread_gap_abs
  - half_total_ratio

This script retrains using only features that work on BOTH holdout periods,
then evaluates on:
  1. Original holdout (2022-23 season)
  2. Extended holdout (2024-25 season from oddsportal)

If profitable on both, the signal is real.
"""
import numpy as np
import pandas as pd
import pickle
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config import RANDOM_SEED, MODELS_DIR
from src.data.loader import get_feature_columns
from src.data.extend_holdout import build_extended_ml_dataset, get_extended_splits
from src.models.train import select_features_rfecv
from src.models.evaluate import print_evaluation, compare_models
from src.betting.strategy import print_strategy_report
from xgboost import XGBClassifier


# Features to explicitly exclude (spread/total dependent)
SPREAD_DEPENDENT_FEATURES = [
    "spread_pred_vs_line",
    "ml_vs_spread_gap",
    "ml_vs_spread_gap_abs",
    "half_total_ratio",
]


def train_no_spread():
    """Train XGBoost without spread-dependent features, evaluate on both holdouts."""

    # ── 1. Build extended dataset and splits ──────────────────────────────
    print("=" * 65)
    print("  TRAINING v5: NO SPREAD-DEPENDENT FEATURES")
    print("=" * 65)

    dataset = build_extended_ml_dataset()
    splits = get_extended_splits(dataset)

    print(f"\n  Split sizes:")
    for name, split_df in splits.items():
        has_odds = split_df["home_ml_decimal"].notna().sum()
        print(f"    {name:>20}: {len(split_df):>6} games  [with odds: {has_odds}]")

    # ── 2. Feature selection: exclude spread-dependent features ───────────
    all_feature_cols = get_feature_columns(dataset)
    print(f"\n  Total available features: {len(all_feature_cols)}")

    # Explicitly exclude known spread-dependent features
    excluded_explicit = [f for f in SPREAD_DEPENDENT_FEATURES if f in all_feature_cols]
    remaining = [f for f in all_feature_cols if f not in SPREAD_DEPENDENT_FEATURES]

    # Also exclude features with >50% NaN in extended holdout
    ext_holdout = splits["extended_holdout"]
    nan_fractions = ext_holdout[remaining].isna().mean()
    high_nan = nan_fractions[nan_fractions > 0.50].index.tolist()
    remaining = [f for f in remaining if f not in high_nan]

    excluded_all = excluded_explicit + high_nan
    print(f"\n  Excluded features ({len(excluded_all)}):")
    for f in excluded_explicit:
        print(f"    [explicit] {f}")
    for f in high_nan:
        nan_pct = nan_fractions[f] * 100
        print(f"    [>50% NaN in ext holdout] {f} ({nan_pct:.0f}% NaN)")
    print(f"\n  Remaining features for RFECV: {len(remaining)}")

    # ── 3. RFECV on remaining features ────────────────────────────────────
    X_train_all = splits["train"][remaining].values
    y_train = splits["train"]["home_win"].values

    feature_cols = select_features_rfecv(
        remaining, X_train_all, y_train,
        min_features=10, step=5,
    )

    # ── 4. Train XGBoost with Optuna-tuned params ─────────────────────────
    X_train = splits["train"][feature_cols].values
    y_train = splits["train"]["home_win"].values
    X_val = splits["validate"][feature_cols].values
    y_val = splits["validate"]["home_win"].values

    print("\n=== TRAINING ===")
    model = XGBClassifier(
        n_estimators=1000,
        max_depth=3,
        learning_rate=0.119599,
        subsample=0.728709,
        colsample_bytree=0.864169,
        min_child_weight=9,
        reg_alpha=0.000483,
        reg_lambda=0.000001,
        gamma=2.750816,
        random_state=RANDOM_SEED,
        eval_metric="logloss",
        early_stopping_rounds=30,
        tree_method="hist",
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    print(f"  Best iteration: {model.best_iteration}")
    print(f"  Features used: {len(feature_cols)}")

    # ── 5. Evaluate on BOTH holdout periods ───────────────────────────────

    # --- Original holdout (2022-23) ---
    # Filter to games with odds only (exclude gap games that may have leaked in)
    orig_holdout = splits["holdout"].copy()
    orig_holdout = orig_holdout[orig_holdout["home_ml_decimal"].notna()].copy()
    X_hold_orig = orig_holdout[feature_cols].values
    y_hold_orig = orig_holdout["home_win"].values
    probs_orig = model.predict_proba(X_hold_orig)[:, 1]

    print("\n" + "#" * 65)
    print("#  ORIGINAL HOLDOUT (2022-23)")
    print("#" * 65)
    results_orig = print_evaluation(y_hold_orig, probs_orig, "Original Holdout (2022-23)")

    orig_holdout["pred_prob"] = probs_orig
    print_strategy_report(orig_holdout, "Original Holdout (2022-23)")

    # --- Extended holdout (2024-25) ---
    ext_holdout = splits["extended_holdout"].copy()
    # Only keep games with ML odds
    ext_holdout = ext_holdout[ext_holdout["home_ml_decimal"].notna()].copy()
    X_hold_ext = ext_holdout[feature_cols].values
    y_hold_ext = ext_holdout["home_win"].values
    probs_ext = model.predict_proba(X_hold_ext)[:, 1]

    print("\n" + "#" * 65)
    print("#  EXTENDED HOLDOUT (2024-25)")
    print("#" * 65)
    results_ext = print_evaluation(y_hold_ext, probs_ext, "Extended Holdout (2024-25)")

    ext_holdout["pred_prob"] = probs_ext
    print_strategy_report(ext_holdout, "Extended Holdout (2024-25)")

    # ── Side-by-side comparison ───────────────────────────────────────────
    compare_models([results_orig, results_ext])

    # ── 6. Feature importance ─────────────────────────────────────────────
    print("\n=== SELECTED FEATURES (v5 no-spread) ===")
    importances = model.feature_importances_
    feat_imp = sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)
    for name, imp in feat_imp:
        bar = "#" * int(imp * 200)
        print(f"  {name:>35}: {imp:.4f} {bar}")

    print(f"\n=== EXCLUDED SPREAD-DEPENDENT FEATURES ===")
    for f in excluded_all:
        print(f"  - {f}")

    # ── 7. Save model artifact ────────────────────────────────────────────
    MODELS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / "moneyline_xgb_v5_no_spread.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({
            "raw_model": model,
            "calibrator": None,
            "calibration_method": "raw",
            "feature_cols": feature_cols,
            "excluded_features": excluded_all,
            "train_date_range": (
                splits["train"]["game_date"].min(),
                splits["train"]["game_date"].max(),
            ),
            "holdout_orig_log_loss": results_orig["log_loss"],
            "holdout_orig_accuracy": results_orig["accuracy"],
            "holdout_ext_log_loss": results_ext["log_loss"],
            "holdout_ext_accuracy": results_ext["accuracy"],
            "model_version": "v5_no_spread",
        }, f)
    print(f"\nModel saved to {model_path}")

    return model, feature_cols, splits


if __name__ == "__main__":
    train_no_spread()
