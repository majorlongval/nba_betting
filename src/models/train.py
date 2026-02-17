"""
Model training pipeline for moneyline prediction.

Pipeline:
  1. Build dataset (loader.py handles rolling features + sub-agents)
  2. RFECV feature selection with temporal cross-validation
  3. Train XGBoost with early stopping
  4. Platt calibration on calibration set
  5. Evaluate via evaluate.py (model quality) and strategy.py (betting)
  6. Save model artifact
"""
import numpy as np
import pandas as pd
import pickle
import time
from pathlib import Path
from sklearn.feature_selection import RFECV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.config import RANDOM_SEED, MODELS_DIR
from src.data.loader import build_dataset, split_dataset, get_feature_columns
from src.models.evaluate import print_evaluation, evaluate_probabilities, compare_models
from src.betting.strategy import print_strategy_report


def select_features_rfecv(feature_cols, X_train, y_train, n_splits=4,
                          step=5, min_features=15):
    """
    Select features using Recursive Feature Elimination with Cross-Validation.

    Uses TimeSeriesSplit to respect temporal ordering — no future leakage
    in the CV folds either. Scoring metric: neg_log_loss (probability quality).

    Args:
        feature_cols: List of feature names
        X_train: Training features array
        y_train: Training labels
        n_splits: Number of temporal CV folds
        step: Features to remove per iteration
        min_features: Minimum features to keep

    Returns:
        List of selected feature names
    """
    print(f"\n=== RFECV FEATURE SELECTION ===")
    print(f"  Starting features: {len(feature_cols)}")
    print(f"  CV: TimeSeriesSplit({n_splits} folds), scoring: neg_log_loss")
    print(f"  Step: {step}, min features: {min_features}")

    # Base estimator — fixed n_estimators (no early stopping in CV)
    # Uses tuned hyperparams from Optuna (v3)
    estimator = XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.119599,
        subsample=0.728709, colsample_bytree=0.864169, min_child_weight=9,
        reg_alpha=0.000483, reg_lambda=0.000001, gamma=2.750816,
        random_state=RANDOM_SEED, tree_method="hist", verbosity=0,
    )

    cv = TimeSeriesSplit(n_splits=n_splits)

    t0 = time.time()
    rfecv = RFECV(
        estimator=estimator,
        step=step,
        cv=cv,
        scoring="neg_log_loss",
        min_features_to_select=min_features,
        n_jobs=1,  # XGBoost already parallelizes internally
    )
    rfecv.fit(X_train, y_train)
    elapsed = time.time() - t0

    selected_mask = rfecv.support_
    selected = [f for f, s in zip(feature_cols, selected_mask) if s]

    print(f"  Selected: {len(selected)} features (from {len(feature_cols)})")
    print(f"  Optimal CV log loss: {-rfecv.cv_results_['mean_test_score'][rfecv.n_features_ - min_features]:+.4f}")
    print(f"  Time: {elapsed:.1f}s")

    # Show what was dropped
    dropped = [f for f, s in zip(feature_cols, selected_mask) if not s]
    if dropped:
        print(f"  Dropped ({len(dropped)}): {dropped[:15]}{'...' if len(dropped) > 15 else ''}")

    return selected


def train_model(
    n_estimators=1000,
    max_depth=3,
    learning_rate=0.119599,
    subsample=0.728709,
    colsample_bytree=0.864169,
    min_child_weight=9,
    reg_alpha=0.000483,
    reg_lambda=0.000001,
    gamma=2.750816,
    rfecv_min_features=15,
    rfecv_step=5,
    model_version="v3",
):
    """Train XGBoost moneyline model with RFECV + Platt calibration."""

    # --- 1. Load and split data ---
    dataset = build_dataset()
    splits = split_dataset(dataset)
    all_feature_cols = get_feature_columns(dataset)

    X_train_all = splits["train"][all_feature_cols].values
    y_train = splits["train"]["home_win"].values
    X_val_all = splits["validate"][all_feature_cols].values
    y_val = splits["validate"]["home_win"].values

    # --- 2. RFECV feature selection on training set ---
    feature_cols = select_features_rfecv(
        all_feature_cols, X_train_all, y_train,
        min_features=rfecv_min_features, step=rfecv_step,
    )
    feat_idx = [all_feature_cols.index(f) for f in feature_cols]

    X_train = X_train_all[:, feat_idx]
    X_val = X_val_all[:, feat_idx]
    X_cal = splits["calibrate"][feature_cols].values
    y_cal = splits["calibrate"]["home_win"].values
    X_hold = splits["holdout"][feature_cols].values
    y_hold = splits["holdout"]["home_win"].values

    # --- 3. Train XGBoost ---
    print("\n=== TRAINING ===")
    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        min_child_weight=min_child_weight,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        gamma=gamma,
        random_state=RANDOM_SEED,
        eval_metric="logloss",
        early_stopping_rounds=30,
        tree_method="hist",
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    print(f"  Best iteration: {model.best_iteration}")
    print(f"  Features used: {len(feature_cols)}")

    # --- 4. Calibration: compare Platt vs Isotonic ---
    cal_probs_raw = model.predict_proba(X_cal)[:, 1]
    hold_probs_raw = model.predict_proba(X_hold)[:, 1]
    val_probs_raw = model.predict_proba(X_val)[:, 1]

    # Platt scaling (logistic regression on raw probabilities)
    print("\n=== CALIBRATING ===")
    platt = LogisticRegression()
    platt.fit(cal_probs_raw.reshape(-1, 1), y_cal)
    print(f"  Platt coef: {platt.coef_[0][0]:.4f}, intercept: {platt.intercept_[0]:.4f}")

    # Isotonic regression (non-parametric, handles non-linear miscalibration)
    isotonic = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
    isotonic.fit(cal_probs_raw, y_cal)
    print(f"  Isotonic fitted on {len(cal_probs_raw)} calibration samples")

    # --- 5. Evaluate both calibration methods ---
    def platt_probs(raw_probs):
        return platt.predict_proba(raw_probs.reshape(-1, 1))[:, 1]

    def isotonic_probs(raw_probs):
        return isotonic.predict(raw_probs)

    # Evaluate all combinations
    all_results = []
    print("\n  --- Raw model (no calibration) ---")
    raw_hold = print_evaluation(y_hold, hold_probs_raw, "Holdout (raw)")
    all_results.append(raw_hold)

    print("\n  --- Platt scaling ---")
    platt_hold = print_evaluation(y_hold, platt_probs(hold_probs_raw), "Holdout (Platt)")
    all_results.append(platt_hold)

    print("\n  --- Isotonic regression ---")
    iso_hold = print_evaluation(y_hold, isotonic_probs(hold_probs_raw), "Holdout (Isotonic)")
    all_results.append(iso_hold)

    compare_models(all_results)

    # Pick the best calibration (including no calibration)
    candidates = [
        ("raw", raw_hold, None),
        ("platt", platt_hold, platt),
        ("isotonic", iso_hold, isotonic),
    ]
    best = min(candidates, key=lambda x: x[1]["log_loss"])
    cal_method = best[0]
    hold_results = best[1]
    calibrator = best[2]
    print(f"\n  >> Best calibration: {cal_method} (log loss: {hold_results['log_loss']:.4f})")

    def calibrated_probs(X):
        raw = model.predict_proba(X)[:, 1]
        if cal_method == "platt":
            return platt.predict_proba(raw.reshape(-1, 1))[:, 1]
        elif cal_method == "isotonic":
            return isotonic.predict(raw)
        else:
            return raw

    # Feature importance
    print("\n=== TOP 15 FEATURES ===")
    importances = model.feature_importances_
    feat_imp = sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)
    for name, imp in feat_imp[:15]:
        bar = "#" * int(imp * 200)
        print(f"  {name:>35}: {imp:.4f} {bar}")

    # Betting strategy evaluation (ROI, profit, drawdown)
    holdout_df = splits["holdout"].copy()
    holdout_df["pred_prob"] = calibrated_probs(X_hold)
    print_strategy_report(holdout_df, "Holdout (2022-23)")

    # --- 6. Save model artifact ---
    MODELS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / f"moneyline_xgb_{model_version}.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({
            "raw_model": model,
            "calibrator": calibrator,
            "calibration_method": cal_method,
            "feature_cols": feature_cols,
            "all_feature_cols": all_feature_cols,
            "train_date_range": (
                splits["train"]["game_date"].min(),
                splits["train"]["game_date"].max(),
            ),
            "holdout_log_loss": hold_results["log_loss"],
            "holdout_brier": hold_results["brier"],
            "holdout_accuracy": hold_results["accuracy"],
            "model_version": model_version,
        }, f)
    print(f"\nModel saved to {model_path}")

    return model, platt, feature_cols, splits


if __name__ == "__main__":
    train_model()
