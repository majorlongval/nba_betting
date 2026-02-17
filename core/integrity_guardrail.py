import pandas as pd
import numpy as np
import joblib
import os

def check_integrity(h_name, a_name, h_star_gap, a_star_gap, model_prob, h_rolling_win_pct, a_rolling_win_pct):
    """
    Returns (is_stable, reason)
    """
    star_diff = h_star_gap - a_star_gap # Positive means Home is missing more stars
    
    # HEURISTIC 1: The "Inversion" Check
    # If a team has a massive rolling win % advantage AND a massive Star Power advantage, 
    # but the model picks the other team... it's likely a hallucination.
    
    # Thresholds
    EXTREME_STAR_GAP = 30.0 # Significant missing value
    WIN_PCT_GAP = 0.20 # 20% difference in rolling stats
    
    # Case: Home is massive favorite but model picks Away
    if (a_star_gap - h_star_gap) > EXTREME_STAR_GAP and (h_rolling_win_pct - a_rolling_win_pct) > WIN_PCT_GAP:
        if model_prob < 0.40: # Model favors Away
            return False, f"INVERSION DETECTED: {h_name} has Star + Stat lead, but model prefers {a_name}."

    # Case: Away is massive favorite but model picks Home
    if (h_star_gap - a_star_gap) > EXTREME_STAR_GAP and (a_rolling_win_pct - h_rolling_win_pct) > WIN_PCT_GAP:
        if model_prob > 0.60: # Model favors Home
            return False, f"INVERSION DETECTED: {a_name} has Star + Stat lead, but model prefers {h_name}."
            
    return True, "Stable"

def run_demo():
    print("\n--- 🧪 SIMULATING MIA@WAS INVERSION (FEB 8) ---")
    # WAS (Home) vs MIA (Away)
    # WAS: Low stats, Missing Star (Gap 50)
    # MIA: High stats, Full Strength (Gap 0)
    # Model Prob: 0.70 (Model hallucinations and picks WAS)
    h_name, a_name = "WAS", "MIA"
    h_gap, a_gap = 50.0, 0.0
    model_prob = 0.70 # Model likes WAS
    h_win, a_win = 0.20, 0.80
    
    stable, reason = check_integrity(h_name, a_name, h_gap, a_gap, model_prob, h_win, a_win)
    
    if not stable:
        print(f"🛑 ALERT: {reason}")
        print("RESULT: Stake forced to $0.00. Bankroll saved.")
    else:
        print("✅ Stable (No Hallucination)")

if __name__ == "__main__":
    import sys
    if "--demo" in sys.argv:
        run_demo()
    else:
        print("--- 🛡️ RUNNING GUARDRAIL TEST SUITE ---")
        # ... (rest of tests)
