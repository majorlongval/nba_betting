"""
Train model WITHOUT any market/odds features — pure game-stats signal test.

Tests whether the model has any predictive power beyond "agree with the market."
Excludes ALL features derived from or dependent on betting odds:
  - Raw odds (decimal, American, implied prob)
  - Vig-derived features (vig_share, vig_adjustment)
  - Market-structure features (favorite_magnitude, is_tossup, is_heavy_fav)
  - Cross-market features (ml_vs_spread_gap, spread_pred_vs_line, half_total_ratio)
  - Total line features (total_points_line, is_high_total, is_low_total, pace_vs_total_line)
  - ATS features that depend on ML odds (ats_vs_ml_gap)

Keeps:
  - Rolling stats (pts_for, pts_against, margin, win_rate, etc.)
  - Sub-agent features based on game stats only (spread_pred_margin, spread_pred_confidence,
    situational features, ATS margin/win_rate, opp_adj features, pace_diff, etc.)
  - Rest days, back-to-back, win streaks

Also computes and prints the "market baseline" for comparison:
  - Log loss, accuracy, and Brier score of the market's own implied probabilities
  - This tells us how good the market itself is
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
from sklearn.metrics import log_loss, brier_score_loss, accuracy_score
from xgboost import XGBClassifier


# --- Features to EXCLUDE: anything derived from or dependent on betting odds ---
ODDS_DEPENDENT_PATTERNS = [
    "implied",       # home_implied_prob, away_implied_prob, any implied
    "decimal",       # home_ml_decimal, away_ml_decimal
    "vig",           # home_vig_share, vig_adjustment
    "spread_pred_vs",  # spread_pred_vs_line (needs spread line)
    "total_points_line",  # raw total line
]

ODDS_DEPENDENT_EXACT = [
    # Raw market odds features
    "home_ml_decimal",
    "away_ml_decimal",
    "home_implied_prob",
    "away_implied_prob",
    # Vig-derived
    "home_vig_share",
    "vig_adjustment",
    # Market structure
    "favorite_magnitude",
    "is_tossup",
    "is_heavy_fav",
    # Cross-market features (need both ML + spread/total)
    "ml_vs_spread_gap",
    "ml_vs_spread_gap_abs",
    "spread_pred_vs_line",
    # Total line features
    "half_total_ratio",
    "total_points_line",
    "is_high_total",
    "is_low_total",
    "pace_vs_total_line",
    # ATS feature needing ML odds
    "ats_vs_ml_gap",
]


def _is_odds_feature(name: str) -> bool:
    """Check if a feature name is market/odds-dependent."""
    # Exact match
    if name in ODDS_DEPENDENT_EXACT:
        return True
    # Pattern match
    for pattern in ODDS_DEPENDENT_PATTERNS:
        if pattern in name:
            return True
    return False


def _compute_market_baseline(y_true, home_decimal, away_decimal, label="Market"):
    """
    Compute the market baseline: what if you just used the odds as your prediction?

    Uses no-vig implied probabilities as the "market model":
        p_home = (1/home_decimal) / (1/home_decimal + 1/away_decimal)

    Returns dict with log_loss, accuracy, brier for the market.
    """
    # No-vig implied probabilities
    home_raw = 1.0 / home_decimal
    away_raw = 1.0 / away_decimal
    total_implied = home_raw + away_raw
    market_prob_home = home_raw / total_implied  # remove vig

    # Market "picks" = just pick the favorite (prob > 0.5)
    market_pred = (market_prob_home > 0.5).astype(int)

    market_ll = log_loss(y_true, market_prob_home)
    market_acc = accuracy_score(y_true, market_pred)
    market_brier = brier_score_loss(y_true, market_prob_home)

    print(f"\n{'='*55}")
    print(f"  MARKET BASELINE: {label}")
    print(f"{'='*55}")
    print(f"  Games:     {len(y_true)}")
    print(f"  Accuracy:  {market_acc:.4f}  (just pick the favorite)")
    print(f"  Log loss:  {market_ll:.4f}")
    print(f"  Brier:     {market_brier:.4f}")
    print(f"  Avg no-vig implied prob: {market_prob_home.mean():.4f}")

    return {
        "label": f"Market ({label})",
        "n_games": len(y_true),
        "accuracy": market_acc,
        "log_loss": market_ll,
        "brier": market_brier,
    }


def train_odds_free():
    """Train XGBoost without any odds/market features, evaluate on both holdouts."""

    # ── 1. Build extended dataset and splits ──────────────────────────────
    print("=" * 65)
    print("  TRAINING v6: ODDS-FREE MODEL (no market features)")
    print("=" * 65)

    dataset = build_extended_ml_dataset()
    splits = get_extended_splits(dataset)

    print(f"\n  Split sizes:")
    for name, split_df in splits.items():
        has_odds = split_df["home_ml_decimal"].notna().sum()
        print(f"    {name:>20}: {len(split_df):>6} games  [with odds: {has_odds}]")

    # ── 2. Feature selection: exclude ALL odds-dependent features ────────
    all_feature_cols = get_feature_columns(dataset)
    print(f"\n  Total available features: {len(all_feature_cols)}")

    # Categorize features
    excluded_odds = [f for f in all_feature_cols if _is_odds_feature(f)]
    remaining = [f for f in all_feature_cols if not _is_odds_feature(f)]

    # Also exclude features with >50% NaN in extended holdout
    ext_holdout = splits["extended_holdout"]
    nan_fractions = ext_holdout[remaining].isna().mean()
    high_nan = nan_fractions[nan_fractions > 0.50].index.tolist()
    remaining = [f for f in remaining if f not in high_nan]

    print(f"\n  Excluded odds-dependent features ({len(excluded_odds)}):")
    for f in sorted(excluded_odds):
        print(f"    [odds] {f}")

    if high_nan:
        print(f"\n  Excluded high-NaN features ({len(high_nan)}):")
        for f in high_nan:
            nan_pct = nan_fractions[f] * 100
            print(f"    [>50% NaN] {f} ({nan_pct:.0f}% NaN)")

    print(f"\n  Remaining features for RFECV: {len(remaining)}")
    for f in sorted(remaining):
        print(f"    {f}")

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

    # ── 5. Evaluate on BOTH holdout periods + market baseline ─────────────

    all_model_results = []
    all_market_results = []

    # --- Original holdout (2022-23) ---
    orig_holdout = splits["holdout"].copy()
    orig_holdout = orig_holdout[orig_holdout["home_ml_decimal"].notna()].copy()
    X_hold_orig = orig_holdout[feature_cols].values
    y_hold_orig = orig_holdout["home_win"].values
    probs_orig = model.predict_proba(X_hold_orig)[:, 1]

    print("\n" + "#" * 65)
    print("#  ORIGINAL HOLDOUT (2022-23)")
    print("#" * 65)

    # Market baseline for original holdout
    market_orig = _compute_market_baseline(
        y_hold_orig,
        orig_holdout["home_ml_decimal"].values,
        orig_holdout["away_ml_decimal"].values,
        "Original Holdout 2022-23",
    )
    all_market_results.append(market_orig)

    # Model evaluation
    results_orig = print_evaluation(y_hold_orig, probs_orig, "Odds-Free Model (2022-23)")
    all_model_results.append(results_orig)

    # Betting strategy (model prob vs actual market odds to find edge)
    orig_holdout["pred_prob"] = probs_orig
    print_strategy_report(orig_holdout, "Odds-Free Model — Original Holdout (2022-23)")

    # --- Extended holdout (2024-25) ---
    ext_holdout = splits["extended_holdout"].copy()
    ext_holdout = ext_holdout[ext_holdout["home_ml_decimal"].notna()].copy()
    X_hold_ext = ext_holdout[feature_cols].values
    y_hold_ext = ext_holdout["home_win"].values
    probs_ext = model.predict_proba(X_hold_ext)[:, 1]

    print("\n" + "#" * 65)
    print("#  EXTENDED HOLDOUT (2024-25)")
    print("#" * 65)

    # Market baseline for extended holdout
    market_ext = _compute_market_baseline(
        y_hold_ext,
        ext_holdout["home_ml_decimal"].values,
        ext_holdout["away_ml_decimal"].values,
        "Extended Holdout 2024-25",
    )
    all_market_results.append(market_ext)

    # Model evaluation
    results_ext = print_evaluation(y_hold_ext, probs_ext, "Odds-Free Model (2024-25)")
    all_model_results.append(results_ext)

    # Betting strategy
    ext_holdout["pred_prob"] = probs_ext
    print_strategy_report(ext_holdout, "Odds-Free Model — Extended Holdout (2024-25)")

    # ── 6. Side-by-side comparison: model vs market ───────────────────────
    print("\n" + "#" * 65)
    print("#  ODDS-FREE MODEL vs MARKET BASELINE")
    print("#" * 65)

    all_results = all_market_results + all_model_results
    compare_models(all_results)

    # Compute deltas
    print(f"\n  --- Signal Analysis ---")
    for i, (model_r, market_r) in enumerate(zip(all_model_results, all_market_results)):
        holdout_name = model_r["label"]
        ll_delta = model_r["log_loss"] - market_r["log_loss"]
        acc_delta = model_r["accuracy"] - market_r["accuracy"]
        brier_delta = model_r["brier"] - market_r["brier"]

        print(f"\n  {holdout_name}:")
        print(f"    Log loss:  model {model_r['log_loss']:.4f} vs market {market_r['log_loss']:.4f}  "
              f"(delta: {ll_delta:+.4f} {'WORSE' if ll_delta > 0 else 'BETTER'})")
        print(f"    Accuracy:  model {model_r['accuracy']:.4f} vs market {market_r['accuracy']:.4f}  "
              f"(delta: {acc_delta:+.4f} {'BETTER' if acc_delta > 0 else 'WORSE'})")
        print(f"    Brier:     model {model_r['brier']:.4f} vs market {market_r['brier']:.4f}  "
              f"(delta: {brier_delta:+.4f} {'WORSE' if brier_delta > 0 else 'BETTER'})")

    # Overall verdict
    print(f"\n  {'='*55}")
    orig_ll_better = all_model_results[0]["log_loss"] < all_market_results[0]["log_loss"]
    ext_ll_better = all_model_results[1]["log_loss"] < all_market_results[1]["log_loss"]

    if orig_ll_better and ext_ll_better:
        print("  VERDICT: Odds-free model BEATS market on BOTH holdouts.")
        print("  >>> There IS predictive signal in the non-market features! <<<")
    elif orig_ll_better or ext_ll_better:
        print("  VERDICT: Mixed results — model beats market on one holdout but not both.")
        print("  Signal is uncertain. Could be noise.")
    else:
        print("  VERDICT: Odds-free model LOSES to market on BOTH holdouts.")
        print("  The non-market features add NO value beyond what odds already know.")

    # ── 7. Feature importance ─────────────────────────────────────────────
    print("\n=== SELECTED FEATURES (v6 odds-free) ===")
    importances = model.feature_importances_
    feat_imp = sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)
    for name, imp in feat_imp:
        bar = "#" * int(imp * 200)
        print(f"  {name:>35}: {imp:.4f} {bar}")

    print(f"\n=== ALL EXCLUDED FEATURES ({len(excluded_odds) + len(high_nan)}) ===")
    for f in sorted(excluded_odds):
        print(f"  [odds-dependent] {f}")
    for f in sorted(high_nan):
        print(f"  [high NaN]       {f}")

    # ── 8. Save model artifact ────────────────────────────────────────────
    MODELS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / "moneyline_xgb_v6_odds_free.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({
            "raw_model": model,
            "calibrator": None,
            "calibration_method": "raw",
            "feature_cols": feature_cols,
            "excluded_features": excluded_odds + high_nan,
            "train_date_range": (
                splits["train"]["game_date"].min(),
                splits["train"]["game_date"].max(),
            ),
            "holdout_orig_log_loss": results_orig["log_loss"],
            "holdout_orig_accuracy": results_orig["accuracy"],
            "holdout_ext_log_loss": results_ext["log_loss"],
            "holdout_ext_accuracy": results_ext["accuracy"],
            "market_orig_log_loss": market_orig["log_loss"],
            "market_ext_log_loss": market_ext["log_loss"],
            "model_version": "v6_odds_free",
        }, f)
    print(f"\nModel saved to {model_path}")

    return model, feature_cols, splits


if __name__ == "__main__":
    train_odds_free()
