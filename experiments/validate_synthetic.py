import pandas as pd
import numpy as np
import os

def get_theoretical_ml(spread):
    """The function under audit."""
    lookup = {
        0.0: 1.91, 0.5: 1.87, 1.0: 1.83, 1.5: 1.76, 2.0: 1.71, 
        2.5: 1.67, 3.0: 1.63, 3.5: 1.57, 4.0: 1.53, 4.5: 1.48, 
        5.0: 1.44, 5.5: 1.40, 6.0: 1.36, 6.5: 1.33, 7.0: 1.30, 
        7.5: 1.28, 8.0: 1.25, 8.5: 1.22, 9.0: 1.20, 9.5: 1.18, 
        10.0: 1.16, 11.0: 1.12, 12.0: 1.10, 13.0: 1.08, 14.0: 1.06
    }
    s = abs(spread)
    if s > 14.0: key = 14.0 # Cap lookup
    else: key = min(lookup.keys(), key=lambda k: abs(k-s))
    
    base_ml = lookup[key] 
    
    if spread < 0: return base_ml
    else:
        prob = 1/base_ml
        return round(1 / (1 - prob), 2)

def us_to_decimal(us_odds):
    try:
        us = float(us_odds)
        if us > 0: return 1 + (us / 100)
        else: return 1 + (100 / abs(us))
    except: return np.nan

def audit_synthetic_function():
    print("--- 🔬 SYNTHETIC ODDS VALIDATION ---")
    
    path = "projects/nba_betting/data/oddsData.csv"
    if not os.path.exists(path): return

    df = pd.read_csv(path)
    df = df[df['moneyLine'] != 'NL']
    df['Actual_ML'] = df['moneyLine'].apply(us_to_decimal)
    df['Spread'] = pd.to_numeric(df['spread'], errors='coerce')
    df = df.dropna(subset=['Actual_ML', 'Spread'])
    
    # Generate Synthetic
    df['Synth_ML'] = df['Spread'].apply(get_theoretical_ml)
    
    # Calculate Error
    df['Error'] = abs(df['Actual_ML'] - df['Synth_ML'])
    df['Error_Pct'] = df['Error'] / df['Actual_ML']
    
    mae = df['Error'].mean()
    mape = df['Error_Pct'].mean()
    
    print(f"Sample Size: {len(df)} historical odds.")
    print(f"Mean Absolute Error (Odds): {mae:.3f}")
    print(f"Mean Absolute % Error:      {mape:.2%}")
    
    # Check Accuracy by Bucket
    print("\n[Accuracy by Spread Range]")
    bins = [0, 3, 7, 10, 20]
    labels = ['Tight (0-3)', 'Medium (3-7)', 'Large (7-10)', 'Blowout (10+)']
    df['Bucket'] = pd.cut(df['Spread'].abs(), bins=bins, labels=labels)
    
    for label in labels:
        subset = df[df['Bucket'] == label]
        err = subset['Error_Pct'].mean()
        print(f"{label:<15} | Error: {err:.2%}")
        
    print("\nVerdict on Confidence Level:")
    if mape < 0.05: print("✅ HIGH CONFIDENCE (Error < 5%)")
    elif mape < 0.10: print("⚠️ MEDIUM CONFIDENCE (Error < 10%)")
    else: print("❌ LOW CONFIDENCE (Error > 10%)")

if __name__ == "__main__":
    audit_synthetic_function()
