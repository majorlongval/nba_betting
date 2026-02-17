"""
Model training and evaluation for moneyline prediction.

Trains XGBoost on the training set, tunes on validation set,
calibrates on calibration set, evaluates on holdout.
"""
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, log_loss, brier_score_loss,
    classification_report, confusion_matrix,
)
from xgboost import XGBClassifier
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.config import RANDOM_SEED, MODELS_DIR, DATA_DIR
from src.data.loader import build_dataset, split_dataset, get_feature_columns


def select_features(feature_cols, X_train, y_train, X_val, y_val, max_features=40):
    """Select top features by importance from a quick XGBoost run."""
    print(f"\n=== FEATURE SELECTION ({len(feature_cols)} -> top {max_features}) ===")
    selector = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        reg_alpha=0.1, reg_lambda=1.0, random_state=RANDOM_SEED,
        eval_metric="logloss", early_stopping_rounds=30, tree_method="hist",
    )
    selector.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    feat_imp = sorted(
        zip(feature_cols, selector.feature_importances_),
        key=lambda x: x[1], reverse=True,
    )
    selected = [f for f, _ in feat_imp[:max_features]]
    dropped = [f for f, imp in feat_imp[max_features:] if imp > 0]
    print(f"  Kept {len(selected)} features, dropped {len(dropped)} with nonzero importance")
    if dropped:
        print(f"  Dropped (nonzero): {dropped[:10]}{'...' if len(dropped) > 10 else ''}")
    return selected


def train_baseline(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_alpha=0.1,
    reg_lambda=1.0,
    max_features=40,
):
    """Train XGBoost moneyline model with full pipeline."""

    # Load data
    dataset = build_dataset()
    splits = split_dataset(dataset)
    all_feature_cols = get_feature_columns(dataset)

    X_train_all = splits["train"][all_feature_cols].values
    y_train = splits["train"]["home_win"].values
    X_val_all = splits["validate"][all_feature_cols].values
    y_val = splits["validate"]["home_win"].values

    # Feature selection (uses validation set for importance ranking only)
    feature_cols = select_features(
        all_feature_cols, X_train_all, y_train, X_val_all, y_val,
        max_features=max_features,
    )
    feat_idx = [all_feature_cols.index(f) for f in feature_cols]

    X_train = X_train_all[:, feat_idx]
    X_val = X_val_all[:, feat_idx]
    X_cal = splits["calibrate"][feature_cols].values
    y_cal = splits["calibrate"]["home_win"].values
    X_hold = splits["holdout"][feature_cols].values
    y_hold = splits["holdout"]["home_win"].values
    
    # Train XGBoost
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
        random_state=RANDOM_SEED,
        eval_metric="logloss",
        early_stopping_rounds=30,
        tree_method="hist",
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    print(f"  Best iteration: {model.best_iteration}")
    
    # Raw model performance
    print("\n=== VALIDATION SET (raw model) ===")
    val_probs = model.predict_proba(X_val)[:, 1]
    val_preds = (val_probs > 0.5).astype(int)
    print(f"  Accuracy: {accuracy_score(y_val, val_preds):.4f}")
    print(f"  Log loss: {log_loss(y_val, val_probs):.4f}")
    print(f"  Brier:    {brier_score_loss(y_val, val_probs):.4f}")
    
    # Calibrate using Platt scaling on calibration set
    # Manual Platt: fit logistic regression on raw model's calibration-set probabilities
    print("\n=== CALIBRATING (Platt scaling on calibration set) ===")
    cal_probs_raw = model.predict_proba(X_cal)[:, 1].reshape(-1, 1)
    platt = LogisticRegression()
    platt.fit(cal_probs_raw, y_cal)
    print(f"  Platt coef: {platt.coef_[0][0]:.4f}, intercept: {platt.intercept_[0]:.4f}")

    # Holdout evaluation (the moment of truth)
    print("\n=== HOLDOUT SET (calibrated model — FINAL EXAM) ===")
    hold_probs_raw = model.predict_proba(X_hold)[:, 1].reshape(-1, 1)
    hold_probs = platt.predict_proba(hold_probs_raw)[:, 1]
    hold_preds = (hold_probs > 0.5).astype(int)
    
    acc = accuracy_score(y_hold, hold_preds)
    ll = log_loss(y_hold, hold_probs)
    brier = brier_score_loss(y_hold, hold_probs)
    
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Log loss:  {ll:.4f}")
    print(f"  Brier:     {brier:.4f}")
    print(f"\n{classification_report(y_hold, hold_preds, target_names=['Away Win', 'Home Win'])}")
    
    cm = confusion_matrix(y_hold, hold_preds)
    print(f"  Confusion matrix:")
    print(f"    TN={cm[0][0]}  FP={cm[0][1]}")
    print(f"    FN={cm[1][0]}  TP={cm[1][1]}")
    
    # Calibration check: bin predictions and compare to actual win rate
    print("\n=== CALIBRATION CHECK ===")
    print(f"  {'Bin':>12} | {'Count':>5} | {'Pred %':>6} | {'Actual %':>8} | {'Gap':>5}")
    print(f"  {'-'*50}")
    holdout_df = splits["holdout"].copy()
    holdout_df["pred_prob"] = hold_probs
    bins = [0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
    holdout_df["bin"] = pd.cut(holdout_df["pred_prob"], bins=bins)
    for b, group in holdout_df.groupby("bin", observed=True):
        if len(group) > 0:
            pred_mean = group["pred_prob"].mean()
            actual_mean = group["home_win"].mean()
            gap = abs(pred_mean - actual_mean)
            print(f"  {str(b):>12} | {len(group):>5} | {pred_mean:>5.1%} | {actual_mean:>7.1%} | {gap:>4.1%}")
    
    # Feature importance
    print("\n=== TOP 15 FEATURES ===")
    importances = model.feature_importances_
    feat_imp = sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)
    for name, imp in feat_imp[:15]:
        bar = "#" * int(imp * 200)
        print(f"  {name:>30}: {imp:.4f} {bar}")
    
    # ROI simulation on holdout
    print("\n=== ROI SIMULATION (holdout) ===")
    roi_result = simulate_roi(holdout_df)
    
    # Save model
    MODELS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / "moneyline_xgb_v1.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({
            "raw_model": model,
            "platt": platt,
            "feature_cols": feature_cols,
            "train_date_range": (splits["train"]["game_date"].min(), splits["train"]["game_date"].max()),
            "holdout_accuracy": acc,
            "holdout_brier": brier,
        }, f)
    print(f"\nModel saved to {model_path}")
    
    return model, platt, feature_cols, splits


def simulate_roi(df: pd.DataFrame, min_edge: float = 0.02, kelly_frac: float = 0.25):
    """
    Simulate betting ROI on a DataFrame with pred_prob and odds columns.
    Uses fractional Kelly criterion.
    """
    bankroll = 100.0  # Start with 100 units
    starting_bankroll = bankroll
    bets_placed = 0
    bets_won = 0
    total_wagered = 0.0
    
    for _, row in df.iterrows():
        pred_prob = row["pred_prob"]
        actual_win = row["home_win"]
        
        # We can bet home or away
        if pred_prob > 0.5:
            # Bet on home
            p = pred_prob
            odds_decimal = row["home_ml_decimal"]
            won = actual_win == 1
        else:
            # Bet on away
            p = 1 - pred_prob
            odds_decimal = row["away_ml_decimal"]
            won = actual_win == 0
        
        if pd.isna(odds_decimal) or odds_decimal <= 1:
            continue
        
        # Kelly: f = (bp - q) / b where b = decimal_odds - 1
        b = odds_decimal - 1
        q = 1 - p
        kelly = (b * p - q) / b
        
        if kelly < min_edge:
            continue
        
        # Fractional Kelly, capped
        bet_size = min(kelly * kelly_frac, 0.05) * bankroll  # Max 5% of bankroll per bet
        bet_size = max(bet_size, 0.5)  # Min 0.5 units
        
        bets_placed += 1
        total_wagered += bet_size
        
        if won:
            bankroll += bet_size * b
            bets_won += 1
        else:
            bankroll -= bet_size
    
    roi = (bankroll - starting_bankroll) / total_wagered * 100 if total_wagered > 0 else 0
    profit = bankroll - starting_bankroll
    win_rate = bets_won / bets_placed * 100 if bets_placed > 0 else 0
    
    print(f"  Bets placed:  {bets_placed}")
    print(f"  Win rate:     {win_rate:.1f}%")
    print(f"  Total wagered: {total_wagered:.1f} units")
    print(f"  Profit/Loss:  {profit:+.2f} units")
    print(f"  ROI:          {roi:+.1f}%")
    print(f"  Final bank:   {bankroll:.2f} units (started at {starting_bankroll})")
    
    return {
        "bets_placed": bets_placed,
        "win_rate": win_rate,
        "total_wagered": total_wagered,
        "profit": profit,
        "roi": roi,
        "final_bankroll": bankroll,
    }


if __name__ == "__main__":
    train_baseline()
