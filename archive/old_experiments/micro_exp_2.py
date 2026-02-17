import pandas as pd
import numpy as np

def micro_exp_blowout_garbage_time():
    print("--- 🔬 MICRO-EXPERIMENT: BLOWOUTS VS. TOTALS (IDEA B) ---")
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    
    # 1. Segment games by spread magnitude
    # Using 'line' (Home spread). Magnitude is abs(line)
    df['spread_magnitude'] = df['line'].abs()
    
    baseline_over_rate = df['TARGET_OVER'].mean()
    print(f"Baseline Over Rate: {baseline_over_rate:.1%}")
    
    # Thresholds for "Blowout Potential"
    thresholds = [5, 10, 15]
    
    print(f"\n{'SPREAD MAGNITUDE':<20} | {'OVER RATE':<10} | {'VOL'}")
    print("-" * 45)
    
    for t in thresholds:
        heavy_fav_games = df[df['spread_magnitude'] >= t]
        if len(heavy_fav_games) == 0: continue
        
        over_rate = heavy_fav_games['TARGET_OVER'].mean()
        diff = over_rate - baseline_over_rate
        print(f"Spread >= {t:<10} | {over_rate:>9.1%} | {len(heavy_fav_games)}")
        
    # 2. Check "Realized" Blowouts (Garbage Time Factor)
    # Did games that actually ended in blowouts go over?
    print(f"\n[REALIZED MARGIN ANALYSIS]")
    df['actual_margin_mag'] = df['PLUS_MINUS_HOME'].abs()
    
    for t in [10, 20, 30]:
        realized_blowout = df[df['actual_margin_mag'] >= t]
        over_rate = realized_blowout['TARGET_OVER'].mean()
        print(f"Final Margin >= {t:<7} | Over Rate: {over_rate:.1%} | Vol: {len(realized_blowout)}")

    # 3. Correlation Check
    corr = df['spread_magnitude'].corr(df['ACTUAL_TOTAL'])
    print(f"\nCorrelation (Spread Mag vs. Final Total): {corr:.4f}")

if __name__ == "__main__":
    micro_exp_blowout_garbage_time()
