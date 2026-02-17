import pandas as pd
import numpy as np

# Load the training data (Clean)
df = pd.read_csv("projects/nba_betting/TRAINING_GROUNDS/v16_features_train_v2.csv")

print("--- 📊 V18 TRAINING DATA DIAGNOSTIC ---")
print(f"Total Rows: {len(df)}")

cols_to_check = ['DIFF_PTS', 'DIFF_EFF', 'DIFF_PM', 'DIFF_STREAK']

for col in cols_to_check:
    print(f"\nFeature: {col}")
    print(f"  Min:  {df[col].min():.2f}")
    print(f"  Max:  {df[col].max():.2f}")
    print(f"  Mean: {df[col].mean():.2f}")
    print(f"  Std:  {df[col].std():.2f}")
    
    # Check for extreme outliers (potential data errors)
    # E.g., if DIFF_PTS is 200, that's impossible.
    outliers = df[abs(df[col]) > 60]
    if len(outliers) > 0:
        print(f"  ⚠️ ALERT: {len(outliers)} rows with {col} > 60 (Possible data corruption)")
        print(outliers[['GAME_DATE', col]].head())

print("\n--- COMPARISON: TONIGHT'S OKC DATA ---")
print("OKC Diff Pts: +8.7")
print("OKC Diff Eff: +12.6")
print("If these values are within 1 Std Dev of the training mean,")
print("then V18 is correct to treat them as 'Normal'.")
print("If they are >2 Std Devs, V18 should see them as 'Significant'.")
