"""
Betting strategy evaluation — separate from model quality.

Takes calibrated probabilities + market odds, applies different betting
strategies, and evaluates profitability.

This is where "profitable or not" is decided. The model just produces
probabilities — this module decides WHAT and HOW MUCH to bet.

Strategies:
  1. Fractional Kelly (parameterized fraction + edge threshold)
  2. Fixed-stake with edge threshold
  3. Kelly sweep (grid search over fraction and threshold)
"""
import numpy as np
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.config import KELLY_FRACTION, MIN_EDGE


def _pick_side(pred_home_prob, home_decimal, away_decimal):
    """
    Decide which side to bet (or pass).

    Returns (side, prob, odds, edge) where side is 'home', 'away', or None.
    """
    pred_away_prob = 1 - pred_home_prob

    home_implied = 1 / home_decimal if home_decimal > 1 else 1.0
    away_implied = 1 / away_decimal if away_decimal > 1 else 1.0

    home_edge = pred_home_prob - home_implied
    away_edge = pred_away_prob - away_implied

    if home_edge >= away_edge:
        return "home", pred_home_prob, home_decimal, home_edge
    else:
        return "away", pred_away_prob, away_decimal, away_edge


def kelly_fraction_stake(prob, decimal_odds, fraction):
    """Kelly criterion bet size as fraction of bankroll."""
    b = decimal_odds - 1
    q = 1 - prob
    f_star = (b * prob - q) / b
    return max(f_star * fraction, 0)


def simulate_strategy(df: pd.DataFrame,
                      strategy: str = "kelly",
                      kelly_frac: float = KELLY_FRACTION,
                      min_edge: float = MIN_EDGE,
                      fixed_stake: float = 1.0,
                      max_bet_pct: float = 0.05,
                      starting_bankroll: float = 100.0) -> dict:
    """
    Simulate a betting strategy on historical data.

    Args:
        df: DataFrame with columns: pred_prob, home_ml_decimal, away_ml_decimal, home_win
        strategy: 'kelly' or 'fixed'
        kelly_frac: Kelly fraction (for kelly strategy)
        min_edge: Minimum edge to place a bet
        fixed_stake: Stake in units (for fixed strategy)
        max_bet_pct: Max bet as fraction of bankroll (kelly only)
        starting_bankroll: Starting bankroll in units

    Returns:
        Dict with all strategy metrics
    """
    bankroll = starting_bankroll
    peak_bankroll = bankroll
    max_drawdown = 0.0
    bets = []

    for _, row in df.iterrows():
        pred_prob = row["pred_prob"]
        home_decimal = row.get("home_ml_decimal", np.nan)
        away_decimal = row.get("away_ml_decimal", np.nan)
        actual = row["home_win"]

        if pd.isna(home_decimal) or pd.isna(away_decimal):
            continue
        if home_decimal <= 1 or away_decimal <= 1:
            continue

        side, prob, odds, edge = _pick_side(pred_prob, home_decimal, away_decimal)

        if edge < min_edge:
            continue

        # Size the bet
        if strategy == "kelly":
            bet_pct = kelly_fraction_stake(prob, odds, kelly_frac)
            bet_pct = min(bet_pct, max_bet_pct)
            bet_size = bet_pct * bankroll
            bet_size = max(bet_size, 0.5)  # minimum 0.5 units
        else:  # fixed
            bet_size = fixed_stake

        # Resolve
        won = (side == "home" and actual == 1) or (side == "away" and actual == 0)
        pnl = bet_size * (odds - 1) if won else -bet_size

        bankroll += pnl
        peak_bankroll = max(peak_bankroll, bankroll)
        drawdown = (peak_bankroll - bankroll) / peak_bankroll if peak_bankroll > 0 else 0
        max_drawdown = max(max_drawdown, drawdown)

        bets.append({
            "side": side,
            "prob": prob,
            "odds": odds,
            "edge": edge,
            "bet_size": bet_size,
            "won": won,
            "pnl": pnl,
            "bankroll": bankroll,
        })

    if not bets:
        return {
            "strategy": strategy,
            "params": {"kelly_frac": kelly_frac, "min_edge": min_edge},
            "bets_placed": 0,
            "win_rate": 0, "roi": 0, "profit": 0,
            "total_wagered": 0, "max_drawdown": 0, "sharpe": 0,
            "final_bankroll": starting_bankroll,
        }

    bets_df = pd.DataFrame(bets)
    total_wagered = bets_df["bet_size"].sum()
    profit = bankroll - starting_bankroll
    roi = profit / total_wagered * 100 if total_wagered > 0 else 0
    win_rate = bets_df["won"].mean() * 100

    # Sharpe ratio (annualized from per-bet returns)
    returns = bets_df["pnl"] / bets_df["bet_size"]
    sharpe = returns.mean() / returns.std() * np.sqrt(len(bets)) if returns.std() > 0 else 0

    return {
        "strategy": strategy,
        "params": {"kelly_frac": kelly_frac, "min_edge": min_edge,
                    "fixed_stake": fixed_stake if strategy == "fixed" else None},
        "bets_placed": len(bets),
        "win_rate": win_rate,
        "roi": roi,
        "profit": profit,
        "total_wagered": total_wagered,
        "max_drawdown": max_drawdown * 100,
        "sharpe": sharpe,
        "final_bankroll": bankroll,
        "avg_edge": bets_df["edge"].mean(),
        "avg_odds": bets_df["odds"].mean(),
    }


def kelly_sweep(df: pd.DataFrame,
                fractions=(0.1, 0.15, 0.2, 0.25, 0.3, 0.5),
                thresholds=(0.01, 0.02, 0.03, 0.05, 0.07, 0.10)) -> pd.DataFrame:
    """
    Grid search over Kelly fraction and edge threshold.

    Returns DataFrame of results sorted by ROI.
    """
    results = []
    for frac in fractions:
        for thresh in thresholds:
            r = simulate_strategy(df, strategy="kelly",
                                  kelly_frac=frac, min_edge=thresh)
            results.append({
                "kelly_frac": frac,
                "min_edge": thresh,
                "bets": r["bets_placed"],
                "win_rate": r["win_rate"],
                "roi": r["roi"],
                "profit": r["profit"],
                "drawdown": r["max_drawdown"],
                "sharpe": r["sharpe"],
            })
    return pd.DataFrame(results).sort_values("roi", ascending=False)


def print_strategy_report(df: pd.DataFrame, label: str = "Holdout"):
    """Run all strategies on data and print comparison."""
    print(f"\n{'='*65}")
    print(f"  BETTING STRATEGY EVALUATION: {label}")
    print(f"  ({len(df)} games available)")
    print(f"{'='*65}")

    # Default Kelly
    kelly = simulate_strategy(df, strategy="kelly")
    _print_result(kelly, "Fractional Kelly (default)")

    # Fixed stake
    fixed = simulate_strategy(df, strategy="fixed", fixed_stake=1.0, min_edge=0.02)
    _print_result(fixed, "Fixed 1u (2% edge)")

    # Conservative Kelly
    conservative = simulate_strategy(df, strategy="kelly", kelly_frac=0.1, min_edge=0.03)
    _print_result(conservative, "Conservative Kelly (f=0.1, edge>3%)")

    # Aggressive Kelly
    aggressive = simulate_strategy(df, strategy="kelly", kelly_frac=0.5, min_edge=0.01)
    _print_result(aggressive, "Aggressive Kelly (f=0.5, edge>1%)")

    # Kelly sweep
    print(f"\n  --- Kelly Sweep (top 10 by ROI) ---")
    sweep = kelly_sweep(df)
    top = sweep[sweep["bets"] >= 10].head(10)
    if len(top) > 0:
        print(f"  {'Frac':>5} {'Edge':>5} {'Bets':>5} {'WinR':>5} "
              f"{'ROI':>7} {'Profit':>8} {'DD':>5} {'Sharpe':>6}")
        print(f"  {'-'*52}")
        for _, row in top.iterrows():
            print(f"  {row['kelly_frac']:>5.2f} {row['min_edge']:>4.0%} "
                  f"{row['bets']:>5.0f} {row['win_rate']:>4.1f}% "
                  f"{row['roi']:>+6.1f}% {row['profit']:>+7.1f}u "
                  f"{row['drawdown']:>4.1f}% {row['sharpe']:>5.1f}")
    else:
        print("  No configurations with 10+ bets")


def _print_result(result: dict, label: str):
    """Print a single strategy result."""
    print(f"\n  {label}:")
    if result["bets_placed"] == 0:
        print(f"    No bets placed")
        return
    print(f"    Bets: {result['bets_placed']}, Win rate: {result['win_rate']:.1f}%")
    print(f"    Wagered: {result['total_wagered']:.1f}u, "
          f"Profit: {result['profit']:+.1f}u, ROI: {result['roi']:+.1f}%")
    print(f"    Max drawdown: {result['max_drawdown']:.1f}%, Sharpe: {result['sharpe']:.2f}")
    print(f"    Avg edge: {result['avg_edge']:.1%}, Avg odds: {result['avg_odds']:.2f}")
