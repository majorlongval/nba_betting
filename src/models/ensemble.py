"""
Ensemble model training for moneyline prediction.

Trains multiple base models, combines them via averaging and stacking,
evaluates all variants, and saves the best ensemble artifact.

Base models:
  1. XGBoost (Optuna-tuned params from v3/v4)
  2. LightGBM (similar depth/lr, early stopping)
  3. Logistic Regression (StandardScaler + L2 regularization)

Ensemble methods:
  A. Simple average of all 3
  B. Simple average of XGBoost + LightGBM only
  C. Stacked meta-learner (LogisticRegression on calibration-set predictions)
"""
import numpy as np
import pandas as pd
import pickle
import time
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier
import lightgbm
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.config import RANDOM_SEED, MODELS_DIR
from src.data.loader import build_dataset, split_dataset, get_feature_columns
from src.models.train import select_features_rfecv
from src.models.evaluate import print_evaluation, compare_models
from src.betting.strategy import print_strategy_report


def train_ensemble(model_version="ensemble_v1"):
    """Train 3 base models + 3 ensemble methods, evaluate all, save best."""

    # ---------------------------------------------------------------
    # 1. Load and split data, run RFECV
    # ---------------------------------------------------------------
    dataset = build_dataset()
    splits = split_dataset(dataset)
    all_feature_cols = get_feature_columns(dataset)

    X_train_all = splits["train"][all_feature_cols].values
    y_train = splits["train"]["home_win"].values
    X_val_all = splits["validate"][all_feature_cols].values
    y_val = splits["validate"]["home_win"].values

    # RFECV feature selection (same as train.py)
    feature_cols = select_features_rfecv(
        all_feature_cols, X_train_all, y_train,
        min_features=15, step=5,
    )
    feat_idx = [all_feature_cols.index(f) for f in feature_cols]

    X_train = X_train_all[:, feat_idx]
    X_val = X_val_all[:, feat_idx]
    X_cal = splits["calibrate"][feature_cols].values
    y_cal = splits["calibrate"]["home_win"].values
    X_hold = splits["holdout"][feature_cols].values
    y_hold = splits["holdout"]["home_win"].values

    print(f"\n  Features selected: {len(feature_cols)}")
    print(f"  Train: {len(y_train)}, Val: {len(y_val)}, "
          f"Cal: {len(y_cal)}, Hold: {len(y_hold)}")

    # ---------------------------------------------------------------
    # 2. Train base models
    # ---------------------------------------------------------------

    # --- 2a. XGBoost (same Optuna-tuned params as train.py) ---
    print("\n=== TRAINING BASE MODEL 1: XGBoost ===")
    t0 = time.time()
    xgb_model = XGBClassifier(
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
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    print(f"  Best iteration: {xgb_model.best_iteration}")
    print(f"  Time: {time.time() - t0:.1f}s")

    # --- 2b. LightGBM ---
    print("\n=== TRAINING BASE MODEL 2: LightGBM ===")
    t0 = time.time()
    lgbm_model = lightgbm.LGBMClassifier(
        n_estimators=1000,
        max_depth=3,
        learning_rate=0.1,
        subsample=0.75,
        colsample_bytree=0.85,
        min_child_samples=20,
        reg_alpha=0.001,
        reg_lambda=0.001,
        num_leaves=8,  # conservative for depth=3
        random_state=RANDOM_SEED,
        verbose=-1,
    )
    lgbm_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lightgbm.early_stopping(30),
            lightgbm.log_evaluation(0),
        ],
    )
    print(f"  Best iteration: {lgbm_model.best_iteration_}")
    print(f"  Time: {time.time() - t0:.1f}s")

    # --- 2c. Logistic Regression (imputed + scaled) ---
    print("\n=== TRAINING BASE MODEL 3: Logistic Regression ===")
    t0 = time.time()
    # LR cannot handle NaN — impute with median, then scale
    imputer = SimpleImputer(strategy="median")
    X_train_imputed = imputer.fit_transform(X_train)
    X_val_imputed = imputer.transform(X_val)
    X_cal_imputed = imputer.transform(X_cal)
    X_hold_imputed = imputer.transform(X_hold)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_val_scaled = scaler.transform(X_val_imputed)
    X_cal_scaled = scaler.transform(X_cal_imputed)
    X_hold_scaled = scaler.transform(X_hold_imputed)

    lr_model = LogisticRegression(
        max_iter=1000,
        C=1.0,
        random_state=RANDOM_SEED,
    )
    lr_model.fit(X_train_scaled, y_train)
    print(f"  Coefficients: {lr_model.coef_.shape[1]}")
    print(f"  Time: {time.time() - t0:.1f}s")

    # ---------------------------------------------------------------
    # 3. Get predictions from each base model on all sets
    # ---------------------------------------------------------------
    print("\n=== GENERATING BASE MODEL PREDICTIONS ===")

    # Calibration set predictions (used to train meta-learner)
    xgb_cal_probs = xgb_model.predict_proba(X_cal)[:, 1]
    lgbm_cal_probs = lgbm_model.predict_proba(X_cal)[:, 1]
    lr_cal_probs = lr_model.predict_proba(X_cal_scaled)[:, 1]

    # Holdout set predictions (used for final evaluation)
    xgb_hold_probs = xgb_model.predict_proba(X_hold)[:, 1]
    lgbm_hold_probs = lgbm_model.predict_proba(X_hold)[:, 1]
    lr_hold_probs = lr_model.predict_proba(X_hold_scaled)[:, 1]

    print(f"  XGBoost holdout mean prob:  {xgb_hold_probs.mean():.4f}")
    print(f"  LightGBM holdout mean prob: {lgbm_hold_probs.mean():.4f}")
    print(f"  LogReg holdout mean prob:   {lr_hold_probs.mean():.4f}")

    # ---------------------------------------------------------------
    # 4. Build ensemble predictions
    # ---------------------------------------------------------------
    print("\n=== BUILDING ENSEMBLES ===")

    # A. Simple average of all 3
    avg3_hold_probs = (xgb_hold_probs + lgbm_hold_probs + lr_hold_probs) / 3
    print(f"  Avg-3 holdout mean prob:    {avg3_hold_probs.mean():.4f}")

    # B. Simple average of XGBoost + LightGBM
    avg2_hold_probs = (xgb_hold_probs + lgbm_hold_probs) / 2
    print(f"  Avg-2 holdout mean prob:    {avg2_hold_probs.mean():.4f}")

    # C. Stacked meta-learner
    # Train on calibration-set predictions, predict on holdout
    meta_X_cal = np.column_stack([xgb_cal_probs, lgbm_cal_probs, lr_cal_probs])
    meta_X_hold = np.column_stack([xgb_hold_probs, lgbm_hold_probs, lr_hold_probs])

    meta_learner = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
    meta_learner.fit(meta_X_cal, y_cal)
    stacked_hold_probs = meta_learner.predict_proba(meta_X_hold)[:, 1]

    print(f"  Stacked holdout mean prob:  {stacked_hold_probs.mean():.4f}")
    print(f"  Meta-learner coefs: XGB={meta_learner.coef_[0][0]:.3f}, "
          f"LGBM={meta_learner.coef_[0][1]:.3f}, "
          f"LR={meta_learner.coef_[0][2]:.3f}")
    print(f"  Meta-learner intercept: {meta_learner.intercept_[0]:.3f}")

    # ---------------------------------------------------------------
    # 5. Evaluate ALL models on holdout
    # ---------------------------------------------------------------
    all_results = []

    print("\n" + "=" * 65)
    print("  INDIVIDUAL BASE MODEL EVALUATIONS")
    print("=" * 65)

    xgb_results = print_evaluation(y_hold, xgb_hold_probs, "XGBoost")
    all_results.append(xgb_results)

    lgbm_results = print_evaluation(y_hold, lgbm_hold_probs, "LightGBM")
    all_results.append(lgbm_results)

    lr_results = print_evaluation(y_hold, lr_hold_probs, "LogReg")
    all_results.append(lr_results)

    print("\n" + "=" * 65)
    print("  ENSEMBLE EVALUATIONS")
    print("=" * 65)

    avg3_results = print_evaluation(y_hold, avg3_hold_probs, "Avg-3 (XGB+LGBM+LR)")
    all_results.append(avg3_results)

    avg2_results = print_evaluation(y_hold, avg2_hold_probs, "Avg-2 (XGB+LGBM)")
    all_results.append(avg2_results)

    stacked_results = print_evaluation(y_hold, stacked_hold_probs, "Stacked Meta-Learner")
    all_results.append(stacked_results)

    # ---------------------------------------------------------------
    # 6. Compare all models side-by-side
    # ---------------------------------------------------------------
    compare_models(all_results)

    # ---------------------------------------------------------------
    # 7. Pick best ensemble by log loss, run strategy report
    # ---------------------------------------------------------------
    ensemble_results = [
        ("avg3", avg3_results, avg3_hold_probs),
        ("avg2", avg2_results, avg2_hold_probs),
        ("stacked", stacked_results, stacked_hold_probs),
    ]
    best_name, best_metrics, best_probs = min(
        ensemble_results, key=lambda x: x[1]["log_loss"]
    )
    print(f"\n>> Best ensemble: {best_name} (log loss: {best_metrics['log_loss']:.4f})")

    # Also check if any base model beats all ensembles
    best_overall = min(all_results, key=lambda x: x["log_loss"])
    print(f">> Best overall:  {best_overall['label']} (log loss: {best_overall['log_loss']:.4f})")

    # Strategy report on best ensemble
    holdout_df = splits["holdout"].copy()
    holdout_df["pred_prob"] = best_probs
    print_strategy_report(holdout_df, f"Holdout — {best_name} ensemble")

    # Also run strategy on best base model for comparison
    base_results_map = {
        "XGBoost": xgb_hold_probs,
        "LightGBM": lgbm_hold_probs,
        "LogReg": lr_hold_probs,
    }
    if best_overall["label"] in base_results_map:
        holdout_df_base = splits["holdout"].copy()
        holdout_df_base["pred_prob"] = base_results_map[best_overall["label"]]
        print_strategy_report(holdout_df_base, f"Holdout — {best_overall['label']} (base)")

    # ---------------------------------------------------------------
    # 8. Save best ensemble artifact
    # ---------------------------------------------------------------
    MODELS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / f"{model_version}.pkl"

    artifact = {
        # Base models
        "xgb_model": xgb_model,
        "lgbm_model": lgbm_model,
        "lr_model": lr_model,
        "lr_imputer": imputer,
        "lr_scaler": scaler,
        # Meta-learner
        "meta_learner": meta_learner,
        # Feature info
        "feature_cols": feature_cols,
        "all_feature_cols": all_feature_cols,
        # Best ensemble method
        "best_ensemble": best_name,
        # Holdout metrics for all models
        "holdout_metrics": {r["label"]: r for r in all_results},
        # Metadata
        "model_version": model_version,
        "train_date_range": (
            splits["train"]["game_date"].min(),
            splits["train"]["game_date"].max(),
        ),
    }

    with open(model_path, "wb") as f:
        pickle.dump(artifact, f)
    print(f"\nEnsemble saved to {model_path}")

    return artifact


def predict_ensemble(artifact: dict, X: np.ndarray, method: str = None):
    """
    Generate ensemble predictions from a saved artifact.

    Args:
        artifact: Loaded pickle artifact from train_ensemble
        X: Feature matrix (must match artifact['feature_cols'])
        method: 'avg3', 'avg2', or 'stacked' (default: artifact's best)

    Returns:
        np.ndarray of predicted probabilities
    """
    if method is None:
        method = artifact["best_ensemble"]

    xgb_probs = artifact["xgb_model"].predict_proba(X)[:, 1]
    lgbm_probs = artifact["lgbm_model"].predict_proba(X)[:, 1]
    X_imputed = artifact["lr_imputer"].transform(X)
    X_scaled = artifact["lr_scaler"].transform(X_imputed)
    lr_probs = artifact["lr_model"].predict_proba(X_scaled)[:, 1]

    if method == "avg3":
        return (xgb_probs + lgbm_probs + lr_probs) / 3
    elif method == "avg2":
        return (xgb_probs + lgbm_probs) / 2
    elif method == "stacked":
        meta_X = np.column_stack([xgb_probs, lgbm_probs, lr_probs])
        return artifact["meta_learner"].predict_proba(meta_X)[:, 1]
    else:
        raise ValueError(f"Unknown ensemble method: {method}")


if __name__ == "__main__":
    train_ensemble()
