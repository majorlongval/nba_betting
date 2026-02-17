"""
Model evaluation — separate from training.

Takes a trained model + data, outputs probability-quality metrics.
NO ROI or betting strategy evaluation here. That lives in src/betting/strategy.py.

Metrics:
  - Log loss (primary — measures calibrated probability quality)
  - Brier score (probability accuracy)
  - Accuracy (classification threshold at 0.5)
  - Calibration table (binned predicted vs actual)
  - Reliability data (for plotting calibration curves)
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, log_loss, brier_score_loss,
    classification_report,
)
from sklearn.calibration import calibration_curve


def evaluate_probabilities(y_true: np.ndarray, y_prob: np.ndarray, label: str = "Model") -> dict:
    """
    Evaluate predicted probabilities against ground truth.

    Args:
        y_true: Binary labels (0/1)
        y_prob: Predicted probability of class 1
        label: Display name for this model/split

    Returns:
        Dict with all metrics
    """
    y_pred = (y_prob > 0.5).astype(int)

    metrics = {
        "label": label,
        "n_games": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "log_loss": log_loss(y_true, y_prob),
        "brier": brier_score_loss(y_true, y_prob),
        "home_win_rate_actual": y_true.mean(),
        "home_win_rate_predicted": (y_pred == 1).mean(),
    }
    return metrics


def calibration_table(y_true: np.ndarray, y_prob: np.ndarray,
                      bins=None) -> pd.DataFrame:
    """
    Bin predictions and compare predicted vs actual win rates.

    Returns DataFrame with columns: bin, count, pred_mean, actual_mean, gap
    """
    if bins is None:
        bins = [0, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 1.0]

    df = pd.DataFrame({"y_true": y_true, "y_prob": y_prob})
    df["bin"] = pd.cut(df["y_prob"], bins=bins)

    rows = []
    for b, group in df.groupby("bin", observed=True):
        if len(group) == 0:
            continue
        rows.append({
            "bin": str(b),
            "count": len(group),
            "pred_mean": group["y_prob"].mean(),
            "actual_mean": group["y_true"].mean(),
            "gap": abs(group["y_prob"].mean() - group["y_true"].mean()),
        })
    return pd.DataFrame(rows)


def reliability_curve(y_true: np.ndarray, y_prob: np.ndarray,
                      n_bins: int = 10) -> tuple:
    """
    Compute reliability curve data (for plotting).

    Returns (fraction_of_positives, mean_predicted_value) arrays.
    """
    return calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")


def print_evaluation(y_true: np.ndarray, y_prob: np.ndarray, label: str = "Model"):
    """Print full evaluation report to stdout."""
    metrics = evaluate_probabilities(y_true, y_prob, label)

    print(f"\n{'='*55}")
    print(f"  MODEL EVALUATION: {label}")
    print(f"{'='*55}")
    print(f"  Games:     {metrics['n_games']}")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Log loss:  {metrics['log_loss']:.4f}")
    print(f"  Brier:     {metrics['brier']:.4f}")

    # Calibration table
    cal = calibration_table(y_true, y_prob)
    print(f"\n  {'Bin':>14} | {'Count':>5} | {'Pred %':>6} | {'Actual %':>8} | {'Gap':>5}")
    print(f"  {'-'*50}")
    for _, row in cal.iterrows():
        print(f"  {row['bin']:>14} | {row['count']:>5} | {row['pred_mean']:>5.1%} "
              f"| {row['actual_mean']:>7.1%} | {row['gap']:>4.1%}")

    # Weighted average calibration error
    if len(cal) > 0:
        total = cal["count"].sum()
        wace = (cal["gap"] * cal["count"]).sum() / total
        print(f"\n  Weighted avg calibration error: {wace:.3f}")

    return metrics


def compare_models(results: list[dict]):
    """
    Print side-by-side comparison of multiple model evaluations.

    Args:
        results: List of dicts from evaluate_probabilities()
    """
    if not results:
        return

    print(f"\n{'='*70}")
    print(f"  MODEL COMPARISON")
    print(f"{'='*70}")
    print(f"  {'Model':<25} {'Acc':>6} {'LogLoss':>8} {'Brier':>7} {'Games':>6}")
    print(f"  {'-'*55}")
    for r in results:
        print(f"  {r['label']:<25} {r['accuracy']:>5.3f} {r['log_loss']:>7.4f} "
              f"{r['brier']:>6.4f} {r['n_games']:>6}")

    # Highlight best
    best_ll = min(results, key=lambda x: x["log_loss"])
    print(f"\n  Best log loss: {best_ll['label']} ({best_ll['log_loss']:.4f})")
