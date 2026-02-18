"""
Margin distribution model for alt line exploitation.

Trains an XGBoost regressor to predict home_margin = home_score - away_score.
Then wraps predictions in a Gaussian distribution using calibration-set residuals,
which lets us compute P(margin > X) for any threshold X.

This enables finding edges in alt lines (alternative spreads) on Mise-o-jeu.

NOTE on spread sign convention in oddsData.csv:
  spread < 0  => home team is favored (e.g., spread=-7 means home -7)
  spread > 0  => away team is favored
  So market_predicted_home_margin = -spread
  Home team "covers" when: home_margin > -spread  (i.e., home_margin + spread > 0)
"""
import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.config import RANDOM_SEED, MODELS_DIR
from src.data.loader import build_dataset, split_dataset, get_feature_columns


def get_margin_feature_columns(df: pd.DataFrame) -> list:
    """
    Return feature columns for the margin regression model.

    Same as get_feature_columns() but also includes 'spread' (the market line)
    and excludes home_win and home_margin (target — leakage).
    Never includes home_score/away_score (those compose the target).
    """
    exclude = {
        "game_date", "home_team", "away_team",
        "home_score", "away_score",          # compose the target
        "home_ml", "away_ml",
        "total", "secondHalfTotal",
        "home_win",
        "home_margin",                        # IS the target — exclude to prevent leakage
    }
    # 'spread' is intentionally NOT in exclude — we want it as a feature
    return [c for c in df.columns if c not in exclude]


def main():
    # ------------------------------------------------------------------ #
    #  1. Load data                                                        #
    # ------------------------------------------------------------------ #
    dataset = build_dataset()
    print()

    # Compute feature list BEFORE adding the target column
    feature_cols = get_margin_feature_columns(dataset)

    # Verify 'spread' is in feature list
    if "spread" in feature_cols:
        print(f"  'spread' column included as feature (market line).")
    else:
        print("\n  WARNING: 'spread' column NOT found in features!")

    print(f"  Total features: {len(feature_cols)}")

    # Compute target column (home_margin = home_score - away_score)
    dataset["home_margin"] = dataset["home_score"] - dataset["away_score"]

    print("\nSplitting by time period...")
    splits = split_dataset(dataset)
    train_df  = splits["train"]
    val_df    = splits["validate"]
    cal_df    = splits["calibrate"]
    hold_df   = splits["holdout"]

    n_train = len(train_df)
    n_val   = len(val_df)
    n_cal   = len(cal_df)
    n_hold  = len(hold_df)
    print(f"\nTrain: {n_train:,} games | Validate: {n_val:,} | Calibrate: {n_cal:,} | Holdout: {n_hold:,}")

    # ------------------------------------------------------------------ #
    #  2. Prepare arrays                                                   #
    # ------------------------------------------------------------------ #
    def prep(df):
        X = df[feature_cols].copy()
        y = df["home_margin"].values
        # Fill NaN with 0 for any missing rolling features
        X = X.fillna(0)
        return X.values.astype(np.float32), y.astype(np.float32)

    X_train, y_train = prep(train_df)
    X_val,   y_val   = prep(val_df)
    X_cal,   y_cal   = prep(cal_df)
    X_hold,  y_hold  = prep(hold_df)

    # ------------------------------------------------------------------ #
    #  3. Model A — XGBoost Regressor (point estimate)                    #
    # ------------------------------------------------------------------ #
    print("\nTraining XGBoost regressor...")

    model = XGBRegressor(
        n_estimators=1000,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=RANDOM_SEED,
        tree_method="hist",
        verbosity=0,
        early_stopping_rounds=30,
        eval_metric="rmse",
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    best_iter = model.best_iteration
    val_pred  = model.predict(X_val)
    val_rmse  = np.sqrt(mean_squared_error(y_val, val_pred))
    print(f"  Best iteration: {best_iter}")
    print(f"  Validate RMSE: {val_rmse:.2f}")

    # ------------------------------------------------------------------ #
    #  4. Model B — Gaussian distribution                                  #
    #     residual_std computed on calibration set                         #
    # ------------------------------------------------------------------ #
    cal_pred      = model.predict(X_cal)
    cal_residuals = y_cal - cal_pred
    residual_std  = float(np.std(cal_residuals))
    print(f"\nCalibration set residual std: {residual_std:.2f} points")

    # ------------------------------------------------------------------ #
    #  5. Holdout evaluation                                               #
    # ------------------------------------------------------------------ #
    hold_pred = model.predict(X_hold)
    rmse  = float(np.sqrt(mean_squared_error(y_hold, hold_pred)))
    mae   = float(mean_absolute_error(y_hold, hold_pred))
    r2    = float(r2_score(y_hold, hold_pred))

    # Correlation between model predictions and actual outcomes
    corr_with_actual = float(np.corrcoef(hold_pred, y_hold)[0, 1])

    # Market baseline: spread column in oddsData uses convention
    #   spread < 0 => home favored, so market_predicted_home_margin = -spread
    spread_vals          = hold_df["spread"].fillna(0).values
    market_pred          = -spread_vals  # market's implied home margin
    corr_with_spread     = float(np.corrcoef(hold_pred, market_pred)[0, 1])

    market_rmse = float(np.sqrt(mean_squared_error(y_hold, market_pred)))
    market_mae  = float(mean_absolute_error(y_hold, market_pred))
    market_r2   = float(r2_score(y_hold, market_pred))

    print("\nHoldout evaluation:")
    print(f"  RMSE: {rmse:.2f}  (market: {market_rmse:.2f})")
    print(f"  MAE:  {mae:.2f}  (market: {market_mae:.2f})")
    print(f"  R²:   {r2:.4f}  (market: {market_r2:.4f})")
    print(f"  Correlation with actual margin: {corr_with_actual:.4f}")
    print(f"  Correlation with market spread: {corr_with_spread:.4f}")

    # ------------------------------------------------------------------ #
    #  6. Cover probability calibration                                    #
    #     P(margin > -spread) vs actual cover rate                        #
    #     "Cover" = home_margin > -spread (home beats the market line)    #
    # ------------------------------------------------------------------ #
    print("\nCover probability calibration (P(margin > market_line)):")
    print(f"  {'Predicted prob':<18} | {'Actual cover':<14} | Count")
    print("  " + "-" * 48)

    # market_line for home team = -spread  (e.g., spread=-7 => home -7 favorite)
    market_line = -spread_vals
    # P(home_margin > market_line) = 1 - CDF((market_line - mean_pred) / std)
    cover_prob = 1.0 - stats.norm.cdf((market_line - hold_pred) / residual_std)

    # Actual cover: did home team beat the market line?
    actual_cover = (y_hold > market_line).astype(int)

    buckets = [0.0, 0.3, 0.5, 0.7, 1.01]
    bucket_labels = ["0.0-0.3", "0.3-0.5", "0.5-0.7", "0.7-1.0"]
    for i, label in enumerate(bucket_labels):
        lo, hi = buckets[i], buckets[i + 1]
        mask = (cover_prob >= lo) & (cover_prob < hi)
        count = mask.sum()
        if count > 0:
            actual_rate = actual_cover[mask].mean() * 100
            print(f"  {label:<18} | {actual_rate:>8.1f}%     | {count:>4d}")
        else:
            print(f"  {label:<18} | {'N/A':>9}     | {count:>4d}")

    # ------------------------------------------------------------------ #
    #  7. Alt line edge simulation                                         #
    #     For absolute thresholds X (e.g., home wins by 7+),              #
    #     compute P(margin > X) for each holdout game.                    #
    #     Flag "edge" where |P - 0.5238| > 0.05 (5% edge vs -110)        #
    # ------------------------------------------------------------------ #
    print("\nAlt line edge simulation (hypothetical -110 on all alt lines, 52.38% break-even):")
    print(f"  {'Threshold':<12} | {'Edge Games':<12} | {'Correct Direction %'}")
    print("  " + "-" * 50)

    implied_prob_110 = 52.38 / 100  # -110 = 52.38% implied

    thresholds = [-10, -7, -5, -3, -1, 1, 3, 5, 7, 10]

    for X in thresholds:
        # P(home_margin > X) for each game using Gaussian
        p_over = 1.0 - stats.norm.cdf((X - hold_pred) / residual_std)

        # Edge: model probability far enough from 50% to beat -110
        # Bet "over X" if p_over > 0.5238, bet "under X" if p_over < (1 - 0.5238) = 0.4762
        edge_mask = (p_over > implied_prob_110) | (p_over < (1 - implied_prob_110))
        n_edge = edge_mask.sum()

        if n_edge == 0:
            print(f"  {X:>+4d}         | {0:>10d}   | N/A")
            continue

        # Actual outcome: did home margin exceed threshold?
        actual_over = (y_hold > X).astype(float)

        # For each edge game, did we bet the correct direction?
        p_edge      = p_over[edge_mask]
        actual_edge = actual_over[edge_mask]

        bet_over = p_edge > implied_prob_110
        correct  = np.where(bet_over, actual_edge, 1 - actual_edge)
        pct_correct = correct.mean() * 100

        print(f"  {X:>+4d}         | {n_edge:>10d}   | {pct_correct:>8.1f}%")

    # ------------------------------------------------------------------ #
    #  8. Feature importance (top 15)                                      #
    # ------------------------------------------------------------------ #
    importance = model.feature_importances_
    importance_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": importance,
    }).sort_values("importance", ascending=False).head(15)

    print("\nTop 15 features by importance:")
    for _, row in importance_df.iterrows():
        print(f"  {row['feature']:<40} {row['importance']:.4f}")

    # ------------------------------------------------------------------ #
    #  9. Save model                                                       #
    # ------------------------------------------------------------------ #
    eval_metrics = {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "corr_with_actual": corr_with_actual,
        "corr_with_spread": corr_with_spread,
        "val_rmse": val_rmse,
        "residual_std": residual_std,
        "n_holdout": n_hold,
        "best_iteration": best_iter,
        "market_rmse": market_rmse,
        "market_mae": market_mae,
        "market_r2": market_r2,
        # Spread sign convention: spread < 0 means home favored
        # market_predicted_home_margin = -spread
        "spread_sign_note": "spread<0=home_favored; market_pred_home_margin=-spread",
    }

    artifact = {
        "model": model,
        "residual_std": residual_std,
        "feature_names": feature_cols,
        "eval_metrics": eval_metrics,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODELS_DIR / "margin_dist_v1.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(artifact, f)

    print(f"\nModel saved to {out_path}")
    print(f"  Features: {len(feature_cols)}")
    print(f"  Residual std: {residual_std:.2f} pts")
    print(f"  Holdout RMSE: {rmse:.2f} | MAE: {mae:.2f} | R²: {r2:.4f}")


if __name__ == "__main__":
    main()
