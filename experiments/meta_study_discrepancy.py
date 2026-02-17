import pandas as pd
import numpy as np
import os

def us_to_decimal(us_odds):
    """Converts US Odds (-150, +130) to Decimal (1.67, 2.30)"""
    try:
        us = float(us_odds)
        if us > 0:
            return 1 + (us / 100)
        else:
            return 1 + (100 / abs(us))
    except:
        return np.nan

def spread_to_theoretical_ml(spread):
    """Returns Theoretical Decimal Odds based on Spread."""
    # Standard distribution map
    lookup = {
        0.0: 1.91, 0.5: 1.87, 1.0: 1.83, 1.5: 1.76, 2.0: 1.71, 
        2.5: 1.67, 3.0: 1.63, 3.5: 1.57, 4.0: 1.53, 4.5: 1.48, 
        5.0: 1.44, 5.5: 1.40, 6.0: 1.36, 6.5: 1.33, 7.0: 1.30, 
        7.5: 1.28, 8.0: 1.25, 8.5: 1.22, 9.0: 1.20, 9.5: 1.18, 
        10.0: 1.16, 11.0: 1.12, 12.0: 1.10, 13.0: 1.08, 14.0: 1.06, 15.0: 1.05
    }
    
    # Positive spread (Underdog) -> Home +3.5
    # Negative spread (Favorite) -> Home -3.5
    
    # If spread is positive (e.g. +3.5), ML should be high (e.g. 2.40)
    # If spread is negative (e.g. -3.5), ML should be low (e.g. 1.57)
    
    s = abs(spread)
    key = min(lookup.keys(), key=lambda k: abs(k-s))
    base_ml = lookup[key] # This is the FAVORITE price (e.g. 1.57)
    
    if spread < 0:
        # Favorite
        return base_ml
    else:
        # Underdog
        # Invert: Dog Price ~ 1 / (1 - 1/FavPrice)
        prob = 1/base_ml
        return round(1 / (1 - prob), 2)

def run_meta_study():
    print("--- 🔬 META STUDY: MARKET DISCREPANCY (2008-2023) ---")
    print("Objective: Find profitable 'Gaps' between Spread-Implied Odds and Actual Odds.")
    
    path = "projects/nba_betting/data/oddsData.csv"
    if not os.path.exists(path):
        print("❌ Error: oddsData.csv not found.")
        return

    df = pd.read_csv(path)
    print(f"Loaded {len(df)} historical records.")
    
    # 1. Clean Data
    df = df[df['moneyLine'] != 'NL'] # Remove 'No Line'
    df['Actual_ML'] = df['moneyLine'].apply(us_to_decimal)
    df['Spread_Line'] = df['spread'] # In this file, +5 means Underdog? Let's check.
    # Row 2: LAL vs HOU. Score 93-95. Spread 5.
    # LAL lost. If Spread 5 means LAL +5, then LAL (93+5=98) > 95. Cover.
    # This file format: spread is positive for home dog? 
    # Usually: 'spread' column aligns with 'team'.
    # Row 1: Utah @ GSW. Spread 1. Utah 117, GSW 96.
    # If Utah was +1, they covered easily. If Utah was -1, they covered.
    
    # Let's assume standard logic: Negative = Fav.
    # Row 4: SAS vs POR. ML -1400. Spread -13. Matches.
    # So Negative is Favorite.
    
    # 2. Calculate Theoretical ML
    df['Theory_ML'] = df['Spread_Line'].apply(spread_to_theoretical_ml)
    
    # 3. Calculate The Gap
    # Gap % = (Actual - Theory) / Theory
    # Positive Gap: Actual ML is HIGHER (Cheaper) than Theory. (Value?)
    # Negative Gap: Actual ML is LOWER (Expensive) than Theory. (Trap?)
    
    df['Gap_Pct'] = (df['Actual_ML'] - df['Theory_ML']) / df['Theory_ML']
    
    # 4. Result Check
    # Did 'team' win?
    df['Win'] = (df['score'] > df['opponentScore']).astype(int)
    
    # 5. Analysis
    # Let's look at Favorites (Spread < 0) where ML is "Suspiciously Cheap" (Gap > 5%)
    # e.g. Spread -7 (Theory 1.30) but ML is 1.45 (+15% Gap). 
    # Why is bookie giving better payout? Is it a trap?
    
    print("\n--- 🕵️ DETECTIVE REPORT ---")
    
    # BUCKET 1: SUSPICIOUSLY CHEAP FAVORITES (Trap?)
    # Spread < -2, Actual ML > Theory ML by 5%+
    traps = df[(df['Spread_Line'] < -2) & (df['Gap_Pct'] > 0.05)]
    win_rate_trap = traps['Win'].mean()
    print(f"\n[Suspiciously Cheap Favorites]")
    print(f"Sample Size: {len(traps)} games")
    print(f"Spread says they dominate, but ML pays 'too well'.")
    print(f"Win Rate: {win_rate_trap:.1%} (Normal Fav win rate ~68%)")
    
    # BUCKET 2: SUSPICIOUSLY EXPENSIVE FAVORITES (Sharps Buying?)
    # Spread < -2, Actual ML < Theory ML by 5%+
    # Bookie cutting payout. They KNOW it's a lock?
    locks = df[(df['Spread_Line'] < -2) & (df['Gap_Pct'] < -0.05)]
    win_rate_lock = locks['Win'].mean()
    print(f"\n[Suspiciously Expensive Favorites]")
    print(f"Sample Size: {len(locks)} games")
    print(f"ML pays terribly compared to Spread.")
    print(f"Win Rate: {win_rate_lock:.1%}")
    
    # BUCKET 3: VALUE DOGS
    # Spread > 2, Actual ML > Theory ML by 10%+
    # Spread says +5 (Theory 2.45), but ML is 2.80.
    value_dogs = df[(df['Spread_Line'] > 2) & (df['Gap_Pct'] > 0.10)]
    roi_dogs = (value_dogs['Win'] * (value_dogs['Actual_ML'] - 1) - (1 - value_dogs['Win'])).mean()
    print(f"\n[Value Dogs (Gap > 10%)]")
    print(f"Sample Size: {len(value_dogs)} games")
    print(f"Win Rate: {value_dogs['Win'].mean():.1%}")
    print(f"ROI: {roi_dogs:+.1%}")

if __name__ == "__main__":
    run_meta_study()
