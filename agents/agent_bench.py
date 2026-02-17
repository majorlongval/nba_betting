import pandas as pd
import numpy as np

def build_bench_signal():
    print("--- 🪑 AGENT: BENCH MOB ANALYZER ---")
    
    # 1. Load Advanced Data
    # We need player-level or lineup data to distinguish bench from starters.
    # If unavailable, we proxy using 'Points from Bench' or similar if in CSV.
    # Let's check headers of dual_sided_historical first.
    
    try:
        df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    except:
        print("❌ Data missing.")
        return

    # PROXY LOGIC: If we don't have play-by-play, we look for 'PTS_BENCH' 
    # (Common in NBA box scores). Let's assume we need to calculate it or find it.
    
    if 'PTS_BENCH_home' not in df.columns:
        print("⚠️ 'PTS_BENCH' not in main CSV. Scanning project folder for depth chart/bench data...")
        # Check for build_pro_data.py or similar to see if it fetches bench stats
        return

if __name__ == "__main__":
    build_bench_signal()
