"""
Hyperparameter tuning with Optuna.

Strategy:
  1. Run RFECV once with default params to get feature set
  2. Bayesian-optimize XGBoost hyperparams (fixed features) on validation log loss
  3. Retrain with best params, compare holdout to v2 baseline
"""
import numpy as np
import optuna
import time
from pathlib import Path
from sklearn.metrics import log_loss
from xgboost import XGBClassifier
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.config import RANDOM_SEED
from src.data.loader import build_dataset, split_dataset, get_feature_columns
from src.models.train import select_features_rfecv

# Suppress Optuna info logs (show only warnings+)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def create_objective(X_train, y_train, X_val, y_val):
    """Create Optuna objective function that minimizes validation log loss."""

    def objective(trial):
        params = {
            "n_estimators": 1000,  # high ceiling, early stopping decides
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "random_state": RANDOM_SEED,
            "eval_metric": "logloss",
            "early_stopping_rounds": 30,
            "tree_method": "hist",
            "verbosity": 0,
        }

        model = XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        val_probs = model.predict_proba(X_val)[:, 1]
        return log_loss(y_val, val_probs)

    return objective


def tune(n_trials=100):
    """Run Optuna hyperparameter search."""
    print("=" * 60)
    print("  OPTUNA HYPERPARAMETER TUNING")
    print("=" * 60)

    # --- 1. Load data ---
    print("\nLoading dataset...")
    dataset = build_dataset()
    splits = split_dataset(dataset)
    all_feature_cols = get_feature_columns(dataset)

    X_train_all = splits["train"][all_feature_cols].values
    y_train = splits["train"]["home_win"].values

    # --- 2. RFECV to get feature set (run once with defaults) ---
    feature_cols = select_features_rfecv(
        all_feature_cols, X_train_all, y_train,
        min_features=15, step=5,
    )
    feat_idx = [all_feature_cols.index(f) for f in feature_cols]

    X_train = X_train_all[:, feat_idx]
    X_val = splits["validate"][feature_cols].values
    y_val = splits["validate"]["home_win"].values
    X_hold = splits["holdout"][feature_cols].values
    y_hold = splits["holdout"]["home_win"].values

    # --- 3. Optuna search ---
    print(f"\n=== RUNNING {n_trials} TRIALS ===")
    print(f"  Features: {len(feature_cols)} (fixed from RFECV)")
    print(f"  Objective: validation log loss")
    print(f"  Train size: {len(y_train)}, Val size: {len(y_val)}")

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))

    t0 = time.time()
    study.optimize(create_objective(X_train, y_train, X_val, y_val), n_trials=n_trials)
    elapsed = time.time() - t0

    print(f"\n  Completed in {elapsed:.0f}s ({elapsed/n_trials:.1f}s/trial)")
    print(f"  Best validation log loss: {study.best_value:.4f}")

    # --- 4. Best params ---
    best = study.best_params
    print(f"\n=== BEST HYPERPARAMETERS ===")
    for k, v in sorted(best.items()):
        if isinstance(v, float):
            print(f"  {k:>20}: {v:.6f}")
        else:
            print(f"  {k:>20}: {v}")

    # --- 5. Retrain with best params, evaluate on holdout ---
    print(f"\n=== RETRAIN WITH BEST PARAMS ===")
    final_model = XGBClassifier(
        n_estimators=1000,
        **best,
        random_state=RANDOM_SEED,
        eval_metric="logloss",
        early_stopping_rounds=30,
        tree_method="hist",
        verbosity=0,
    )
    final_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    print(f"  Best iteration: {final_model.best_iteration}")

    # Holdout evaluation
    hold_probs = final_model.predict_proba(X_hold)[:, 1]
    hold_ll = log_loss(y_hold, hold_probs)
    hold_acc = np.mean((hold_probs > 0.5).astype(int) == y_hold)
    from sklearn.metrics import brier_score_loss
    hold_brier = brier_score_loss(y_hold, hold_probs)

    print(f"\n=== HOLDOUT COMPARISON ===")
    print(f"  {'Metric':<15} {'v2 baseline':>12} {'Tuned':>12} {'Delta':>10}")
    print(f"  {'-'*50}")
    print(f"  {'Log loss':<15} {'0.6393':>12} {hold_ll:>12.4f} {hold_ll - 0.6393:>+10.4f}")
    print(f"  {'Brier':<15} {'0.2239':>12} {hold_brier:>12.4f} {hold_brier - 0.2239:>+10.4f}")
    print(f"  {'Accuracy':<15} {'0.6370':>12} {hold_acc:>12.4f} {hold_acc - 0.6370:>+10.4f}")

    # Validation comparison
    val_probs_default = XGBClassifier(
        n_estimators=500, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        reg_alpha=0.1, reg_lambda=1.0, random_state=RANDOM_SEED,
        eval_metric="logloss", early_stopping_rounds=30,
        tree_method="hist", verbosity=0,
    ).fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False).predict_proba(X_val)[:, 1]
    val_ll_default = log_loss(y_val, val_probs_default)

    val_probs_tuned = final_model.predict_proba(X_val)[:, 1]
    val_ll_tuned = log_loss(y_val, val_probs_tuned)
    print(f"\n  Validation log loss: default={val_ll_default:.4f}, tuned={val_ll_tuned:.4f}")

    # Top 5 trials
    print(f"\n=== TOP 5 TRIALS ===")
    trials = sorted(study.trials, key=lambda t: t.value)[:5]
    for i, t in enumerate(trials):
        print(f"  #{i+1}: val_ll={t.value:.4f} | depth={t.params['max_depth']}, "
              f"lr={t.params['learning_rate']:.4f}, sub={t.params['subsample']:.2f}")

    # Print params ready to paste into train.py
    print(f"\n=== PASTE INTO train.py ===")
    print(f"train_model(")
    print(f"    n_estimators=1000,")
    for k, v in sorted(best.items()):
        if isinstance(v, float):
            print(f"    {k}={v:.6f},")
        else:
            print(f"    {k}={v},")
    print(f")")

    return study, best, final_model, feature_cols


if __name__ == "__main__":
    tune(n_trials=100)
