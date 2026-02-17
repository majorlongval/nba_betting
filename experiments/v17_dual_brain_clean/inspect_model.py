import joblib
import pandas as pd

path = 'projects/nba_betting/experiments/v17_dual_brain_clean/model_ml_clean.pkl'
data = joblib.load(path)
features = data['features']

print(f"Model expects {len(features)} features.")
print("First 20 features:", features[:20])

# Check if we have the RAW rolling stats or just diffs
print("\nChecking for specific keywords:")
print("Contains 'ROLL10'? ", any('ROLL10' in f for f in features))
print("Contains 'HOME_'? ", any('HOME_' in f for f in features))
print("Contains 'AWAY_'? ", any('AWAY_' in f for f in features))
