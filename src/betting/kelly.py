"""
Kelly Criterion bet sizing engine.

All outputs are in units (1 unit = your base bet size).
Uses fractional Kelly for safety.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.config import KELLY_FRACTION, MIN_EDGE, MAX_BET_UNITS, MIN_BET_UNITS


def kelly_stake(prob: float, decimal_odds: float, fraction: float = KELLY_FRACTION) -> float:
    """
    Calculate Kelly bet size in units.
    
    Args:
        prob: Our estimated probability of winning
        decimal_odds: Decimal odds offered (e.g., 2.10)
        fraction: Kelly fraction (0.25 = quarter Kelly)
    
    Returns:
        Bet size in units (0 if no edge)
    """
    if decimal_odds <= 1 or pd.isna(decimal_odds) or pd.isna(prob):
        return 0.0
    
    b = decimal_odds - 1  # Net profit per unit wagered if we win
    q = 1 - prob
    
    # Kelly formula: f* = (bp - q) / b
    f_star = (b * prob - q) / b
    
    if f_star <= MIN_EDGE:
        return 0.0
    
    # Apply fractional Kelly and cap
    stake = f_star * fraction
    stake = min(stake, MAX_BET_UNITS / 100)  # As fraction of bankroll
    stake = max(stake, MIN_BET_UNITS / 100)
    
    return stake


def size_bets(predictions: pd.DataFrame) -> pd.DataFrame:
    """
    Given a DataFrame with pred_prob, home_ml_decimal, away_ml_decimal,
    compute bet recommendations.
    
    Returns DataFrame with:
        side: 'home' or 'away'
        confidence: model probability for the side we're betting
        edge: our prob - implied prob
        stake_pct: fraction of bankroll to wager
        stake_units: bet size in units (assuming 100-unit bankroll)
    """
    results = []
    
    for _, row in predictions.iterrows():
        pred_home = row["pred_prob"]
        pred_away = 1 - pred_home
        
        home_decimal = row.get("home_ml_decimal", np.nan)
        away_decimal = row.get("away_ml_decimal", np.nan)
        
        # Calculate edge for both sides
        home_implied = 1 / home_decimal if home_decimal > 0 else 0
        away_implied = 1 / away_decimal if away_decimal > 0 else 0
        
        home_edge = pred_home - home_implied
        away_edge = pred_away - away_implied
        
        # Pick the side with the bigger edge
        if home_edge > away_edge and home_edge > MIN_EDGE:
            side = "home"
            prob = pred_home
            odds = home_decimal
            edge = home_edge
        elif away_edge > MIN_EDGE:
            side = "away"
            prob = pred_away
            odds = away_decimal
            edge = away_edge
        else:
            results.append({
                "home_team": row.get("home_team", ""),
                "away_team": row.get("away_team", ""),
                "side": "PASS",
                "confidence": max(pred_home, pred_away),
                "edge": max(home_edge, away_edge),
                "stake_pct": 0,
                "stake_units": 0,
            })
            continue
        
        stake_pct = kelly_stake(prob, odds)
        stake_units = stake_pct * 100  # Convert to units (100-unit bankroll)
        
        results.append({
            "home_team": row.get("home_team", ""),
            "away_team": row.get("away_team", ""),
            "side": side,
            "confidence": prob,
            "edge": edge,
            "stake_pct": stake_pct,
            "stake_units": round(stake_units, 2),
        })
    
    return pd.DataFrame(results)


def print_recommendations(bets_df: pd.DataFrame):
    """Pretty-print bet recommendations."""
    active = bets_df[bets_df["side"] != "PASS"]
    passed = bets_df[bets_df["side"] == "PASS"]
    
    if len(active) == 0:
        print("No bets today — no edge found.")
        return
    
    print(f"\n{'='*65}")
    print(f"  BET RECOMMENDATIONS ({len(active)} plays, {len(passed)} passed)")
    print(f"{'='*65}")
    print(f"  {'Matchup':<25} {'Pick':<8} {'Conf':>5} {'Edge':>5} {'Units':>6}")
    print(f"  {'-'*55}")
    
    for _, row in active.sort_values("stake_units", ascending=False).iterrows():
        matchup = f"{row['away_team']} @ {row['home_team']}"
        pick = row["home_team"] if row["side"] == "home" else row["away_team"]
        print(f"  {matchup:<25} {pick:<8} {row['confidence']:>4.0%} {row['edge']:>+4.0%} {row['stake_units']:>5.1f}u")
    
    total_risk = active["stake_units"].sum()
    print(f"\n  Total risk: {total_risk:.1f} units")


if __name__ == "__main__":
    # Demo
    demo = pd.DataFrame([
        {"home_team": "BOS", "away_team": "NYK", "pred_prob": 0.72, 
         "home_ml_decimal": 1.50, "away_ml_decimal": 2.60},
        {"home_team": "LAL", "away_team": "GSW", "pred_prob": 0.45,
         "home_ml_decimal": 2.10, "away_ml_decimal": 1.75},
        {"home_team": "MIA", "away_team": "CLE", "pred_prob": 0.51,
         "home_ml_decimal": 1.90, "away_ml_decimal": 1.95},
    ])
    bets = size_bets(demo)
    print_recommendations(bets)
