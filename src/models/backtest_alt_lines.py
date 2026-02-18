"""
Backtest alt line betting using the margin distribution model (margin_dist_v1.pkl).

Compares two probability estimators for P(home_margin > X):
  - Our model:  uses XGBoost predicted mean
  - Market:     uses -spread as the mean (market's implied home margin)
Both use the SAME residual_std (from calibration set) for the Gaussian distribution.

This isolates whether our point estimate adds value beyond the market spread.

Spread sign convention in oddsData.csv:
  spread < 0  => home team is favored (e.g., spread=-7 means home -7)
  spread > 0  => away team is favored
  market_predicted_home_margin = -spread
"""
import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_error

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.config import MODELS_DIR
from src.data.loader import build_dataset, split_dataset


# ---------------------------------------------------------------------------
# 1. Load data and model
# ---------------------------------------------------------------------------

print("=" * 70)
print("NBA ALT LINE BACKTEST — Margin Distribution Model vs Market")
print("=" * 70)

print("\n[1] Loading data and model...")
dataset = build_dataset()
print()
splits = split_dataset(dataset)
hold_df = splits["holdout"].copy()

# Compute target
hold_df["home_margin"] = hold_df["home_score"] - hold_df["away_score"]
y_hold = hold_df["home_margin"].values

artifact_path = MODELS_DIR / "margin_dist_v1.pkl"
with open(artifact_path, "rb") as f:
    artifact = pickle.load(f)

model         = artifact["model"]
residual_std  = artifact["residual_std"]
feature_names = artifact["feature_names"]

print(f"\nModel loaded: {artifact_path.name}")
print(f"  Features:     {len(feature_names)}")
print(f"  residual_std: {residual_std:.4f} pts")

# ---------------------------------------------------------------------------
# 2. Reconstruct features and get predictions
# ---------------------------------------------------------------------------

print("\n[2] Reconstructing features for holdout set...")

# Handle NaN spreads
n_nan_spread = hold_df["spread"].isna().sum()
print(f"  NaN spreads:  {n_nan_spread} / {len(hold_df)} games")
if n_nan_spread > 0:
    print(f"  NOTE: {n_nan_spread} games with NaN spread will be EXCLUDED from spread-dependent analysis.")

# Build feature matrix using saved feature names
X_hold = hold_df[feature_names].fillna(0).values.astype("float32")

# Model predictions
model_pred = model.predict(X_hold)

# Market baseline: market expects home_margin = -spread
spread_vals = hold_df["spread"].values
market_pred = -spread_vals   # NaN where spread is NaN

# Mask for games with valid spread data
valid_mask = ~np.isnan(spread_vals)
n_valid = valid_mask.sum()
print(f"  Games with valid spread: {n_valid}")

# ---------------------------------------------------------------------------
# 3. Model vs Market RMSE
# ---------------------------------------------------------------------------

print("\n" + "=" * 70)
print("MODEL vs MARKET RMSE (on holdout set)")
print("=" * 70)

y_v      = y_hold[valid_mask]
model_v  = model_pred[valid_mask]
market_v = market_pred[valid_mask]

model_rmse  = np.sqrt(mean_squared_error(y_v, model_v))
market_rmse = np.sqrt(mean_squared_error(y_v, market_v))
model_mae   = mean_absolute_error(y_v, model_v)
market_mae  = mean_absolute_error(y_v, market_v)
model_r2    = float(1 - np.sum((y_v - model_v)**2) / np.sum((y_v - y_v.mean())**2))
market_r2   = float(1 - np.sum((y_v - market_v)**2) / np.sum((y_v - y_v.mean())**2))

print(f"\n{'Metric':<12}  {'Model':>10}  {'Market':>10}  {'Winner':>10}")
print("-" * 50)
print(f"{'RMSE':<12}  {model_rmse:>10.4f}  {market_rmse:>10.4f}  {'Model' if model_rmse < market_rmse else 'Market':>10}")
print(f"{'MAE':<12}  {model_mae:>10.4f}  {market_mae:>10.4f}  {'Model' if model_mae < market_mae else 'Market':>10}")
print(f"{'R²':<12}  {model_r2:>10.4f}  {market_r2:>10.4f}  {'Model' if model_r2 > market_r2 else 'Market':>10}")

corr_model  = float(np.corrcoef(model_v, y_v)[0, 1])
corr_market = float(np.corrcoef(market_v, y_v)[0, 1])
print(f"{'Correlation':<12}  {corr_model:>10.4f}  {corr_market:>10.4f}  {'Model' if corr_model > corr_market else 'Market':>10}")
print(f"\n  Total holdout games: {len(y_hold)} | Games with spread: {n_valid}")

# ---------------------------------------------------------------------------
# 4. Edge computation
# ---------------------------------------------------------------------------

THRESHOLDS = [-15, -12, -10, -7, -5, -3, -1, 0, 1, 3, 5, 7, 10, 12, 15]
MIN_EDGES  = [0.03, 0.05, 0.07]

print("\n" + "=" * 70)
print("EDGE DISTRIBUTION (p_model - p_market) per threshold")
print("=" * 70)

# For valid games only
y_v      = y_hold[valid_mask]
model_v  = model_pred[valid_mask]
market_v = market_pred[valid_mask]

print(f"\n  Using {n_valid} games with valid spreads.")
print(f"\n{'Threshold X':>12} | {'Mean Edge':>10} | {'Std Edge':>10} | {'P5':>8} | {'P25':>8} | {'P75':>8} | {'P95':>8}")
print("-" * 75)

for X in THRESHOLDS:
    p_model_x  = 1.0 - stats.norm.cdf((X - model_v)  / residual_std)
    p_market_x = 1.0 - stats.norm.cdf((X - market_v) / residual_std)
    edge = p_model_x - p_market_x
    p5, p25, p75, p95 = np.percentile(edge, [5, 25, 75, 95])
    print(f"  {X:>+5d}        | {edge.mean():>+10.5f} | {edge.std():>10.5f} | {p5:>+8.4f} | {p25:>+8.4f} | {p75:>+8.4f} | {p95:>+8.4f}")

# ---------------------------------------------------------------------------
# 5. Betting simulation — per threshold and min_edge combination
# ---------------------------------------------------------------------------

print("\n" + "=" * 70)
print("BETTING SIMULATION — Threshold x Min Edge (alt lines at -110)")
print("=" * 70)
print(f"  Payout: win +0.909u, lose -1u  |  Break-even: 52.38%")
print()

# We'll collect all results in a list, then display as a table
results = []

for X in THRESHOLDS:
    p_model_x  = 1.0 - stats.norm.cdf((X - model_v)  / residual_std)
    p_market_x = 1.0 - stats.norm.cdf((X - market_v) / residual_std)
    edge_arr   = p_model_x - p_market_x
    actual_over = (y_v > X).astype(float)

    for min_edge in MIN_EDGES:
        # Over bets: model says P(margin > X) is meaningfully above market
        over_mask  = edge_arr >  min_edge
        # Under bets: model says P(margin < X) is meaningfully above market
        under_mask = edge_arr < -min_edge

        n_over  = over_mask.sum()
        n_under = under_mask.sum()
        n_bets  = n_over + n_under

        if n_bets == 0:
            results.append({
                "X": X, "min_edge": min_edge,
                "n_bets": 0, "win_rate": np.nan,
                "roi": np.nan, "sharpe": np.nan,
                "pnl": np.array([]),
            })
            continue

        # Build P&L array
        pnl_list = []

        # Over bets
        if n_over > 0:
            wins_over = actual_over[over_mask]
            pnl_over  = np.where(wins_over == 1, 0.909090909, -1.0)
            pnl_list.append(pnl_over)

        # Under bets
        if n_under > 0:
            wins_under = 1.0 - actual_over[under_mask]
            pnl_under  = np.where(wins_under == 1, 0.909090909, -1.0)
            pnl_list.append(pnl_under)

        pnl_all   = np.concatenate(pnl_list)
        total_pnl = pnl_all.sum()
        roi       = total_pnl / n_bets
        win_rate  = (pnl_all > 0).mean()

        # Sharpe: annualize using std of per-bet returns (simple, not time-based)
        if pnl_all.std() > 0:
            sharpe = (pnl_all.mean() / pnl_all.std()) * np.sqrt(n_bets)
        else:
            sharpe = np.nan

        results.append({
            "X": X, "min_edge": min_edge,
            "n_bets": n_bets, "win_rate": win_rate,
            "roi": roi, "sharpe": sharpe,
            "pnl": pnl_all,
        })

# Print table
print(f"{'X':>6} | {'MinEdge':>8} | {'N Bets':>7} | {'Win Rate':>9} | {'ROI':>8} | {'Sharpe':>8}")
print("-" * 60)
for r in results:
    roi_str    = f"{r['roi']*100:>+7.2f}%" if not np.isnan(r["roi"]) else "     N/A"
    wr_str     = f"{r['win_rate']*100:>8.1f}%" if not np.isnan(r["win_rate"]) else "      N/A"
    sharpe_str = f"{r['sharpe']:>8.3f}" if not np.isnan(r.get("sharpe", np.nan)) else "     N/A"
    print(f"  {r['X']:>+4d}  | {r['min_edge']*100:>7.0f}%  | {r['n_bets']:>7d} | {wr_str} | {roi_str} | {sharpe_str}")

# ---------------------------------------------------------------------------
# 6. Combined strategy (all thresholds pooled, one-bet-per-game)
# ---------------------------------------------------------------------------

print("\n" + "=" * 70)
print("COMBINED STRATEGY — All thresholds pooled (deduplicated by game+direction)")
print("=" * 70)

for min_edge in MIN_EDGES:
    # For each game, across all thresholds, collect all (game_idx, direction, p&l) tuples
    # Deduplicate by game_idx: take the bet with the largest |edge| per game
    # direction: +1 = over, -1 = under
    from collections import defaultdict

    best_per_game = {}  # game_idx -> (edge_magnitude, pnl_value)

    for X in THRESHOLDS:
        p_model_x  = 1.0 - stats.norm.cdf((X - model_v)  / residual_std)
        p_market_x = 1.0 - stats.norm.cdf((X - market_v) / residual_std)
        edge_arr   = p_model_x - p_market_x
        actual_over = (y_v > X).astype(float)

        for i in range(n_valid):
            edge_i = edge_arr[i]
            if abs(edge_i) > min_edge:
                direction = 1 if edge_i > 0 else -1
                pnl_i = 0.909090909 if (direction == 1 and actual_over[i] == 1) or \
                                        (direction == -1 and actual_over[i] == 0) else -1.0
                # Keep the bet with the largest edge magnitude for this game
                if i not in best_per_game or abs(edge_i) > best_per_game[i][0]:
                    best_per_game[i] = (abs(edge_i), pnl_i)

    if not best_per_game:
        print(f"\n  Min edge {min_edge*100:.0f}%: 0 bets")
        continue

    pnl_combined = np.array([v[1] for v in best_per_game.values()])
    n_bets_c     = len(pnl_combined)
    roi_c        = pnl_combined.sum() / n_bets_c
    wr_c         = (pnl_combined > 0).mean()
    sharpe_c     = (pnl_combined.mean() / pnl_combined.std()) * np.sqrt(n_bets_c) \
                   if pnl_combined.std() > 0 else np.nan

    print(f"\n  Min edge {min_edge*100:.0f}%:")
    print(f"    N bets:   {n_bets_c}")
    print(f"    Win rate: {wr_c*100:.1f}%")
    print(f"    ROI:      {roi_c*100:+.2f}%")
    print(f"    Sharpe:   {sharpe_c:.3f}" if not np.isnan(sharpe_c) else "    Sharpe: N/A")

# ---------------------------------------------------------------------------
# 7. Calibration check
# ---------------------------------------------------------------------------

print("\n" + "=" * 70)
print("CALIBRATION CHECK — Are the edges real?")
print("=" * 70)

# Show for key thresholds: X in [-7, 0, 7]
key_thresholds = [-7, 0, 7]
bucket_bounds  = [(-1.0, -0.05), (-0.05, -0.02), (-0.02, 0.02), (0.02, 0.05), (0.05, 1.0)]
bucket_labels  = ["< -0.05 (strong under)", "-0.05 to -0.02", "-0.02 to +0.02 (no edge)", "+0.02 to +0.05", "> +0.05 (strong over)"]

for X in key_thresholds:
    print(f"\n  Threshold X = {X:+d}:")
    p_model_x  = 1.0 - stats.norm.cdf((X - model_v)  / residual_std)
    p_market_x = 1.0 - stats.norm.cdf((X - market_v) / residual_std)
    edge_arr    = p_model_x - p_market_x
    actual_over = (y_v > X).astype(float)

    print(f"    {'Bucket':<30} | {'Actual P(over)':>14} | {'Mean p_model':>13} | {'Mean p_mkt':>12} | {'Count':>6}")
    print("    " + "-" * 85)

    for (lo, hi), label in zip(bucket_bounds, bucket_labels):
        mask  = (edge_arr >= lo) & (edge_arr < hi)
        count = mask.sum()
        if count < 5:
            print(f"    {label:<30} | {'(< 5 samples)':>14} |  {'':>12} |  {'':>12} | {count:>6}")
            continue
        actual_p  = actual_over[mask].mean()
        mean_pmod = p_model_x[mask].mean()
        mean_pmkt = p_market_x[mask].mean()
        print(f"    {label:<30} | {actual_p:>14.4f} | {mean_pmod:>13.4f} | {mean_pmkt:>12.4f} | {count:>6}")

# ---------------------------------------------------------------------------
# 8. Key takeaways
# ---------------------------------------------------------------------------

print("\n" + "=" * 70)
print("KEY TAKEAWAYS")
print("=" * 70)

print(f"""
1. MODEL vs MARKET POINT ESTIMATE:
   - Model RMSE: {model_rmse:.4f}  |  Market RMSE: {market_rmse:.4f}
   - Model MAE:  {model_mae:.4f}  |  Market MAE:  {market_mae:.4f}
   - Model R²:   {model_r2:.4f}   |  Market R²:   {market_r2:.4f}
   - The {'MODEL' if model_rmse < market_rmse else 'MARKET SPREAD'} produces a better point estimate (lower RMSE).
   - Difference in RMSE: {abs(model_rmse - market_rmse):.4f} pts (approx {abs(model_rmse - market_rmse) / market_rmse * 100:.2f}% improvement).

2. EDGE SIZE:
   - Edges (p_model - p_market) are tiny because both use the SAME residual_std.
   - The edge is driven entirely by model_pred vs -spread point estimate differences.
   - Since model RMSE ≈ market RMSE, edges tend to cancel out (noise).

3. PROFITABILITY vs -110:
   - Break-even: 52.38% win rate required.
   - Best ROI results are summarized in the betting simulation table above.
   - A positive ROI with meaningful N bets (>30) would signal real edge.

4. CALIBRATION:
   - If the edges are real, the "strong over" bucket should show actual P(over) > mean p_model.
   - If actual rates match predicted rates, the Gaussian model is well-calibrated.
   - Miscalibration in one direction = the market knows something we don't.
""")

print("Done.")
