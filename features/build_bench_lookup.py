import pandas as pd
import numpy as np

# Load bench data
bench = pd.read_csv('projects/nba_betting/data/bench_stats_raw.csv')

# Separate starters vs bench
starters = bench[bench['is_starter'] == True].groupby('TEAM_ID').agg({
    'PLUS_MINUS': 'mean'
}).rename(columns={'PLUS_MINUS': 'starter_net'})

bench_only = bench[bench['is_starter'] == False].groupby('TEAM_ID').agg({
    'PLUS_MINUS': 'mean'
}).rename(columns={'PLUS_MINUS': 'bench_net'})

# Combine
net_rating = starters.join(bench_only, how='outer').fillna(0)
net_rating['bench_depth_score'] = net_rating['bench_net'] - net_rating['bench_net'].mean()

# Save as lookup
net_rating.to_csv('projects/nba_betting/data/bench_depth_lookup.csv')

print("--- 🏀 BENCH MOB NET RATING ---")
print(net_rating.sort_values('bench_depth_score', ascending=False).head(10))
print("\nSaved to: bench_depth_lookup.csv")
