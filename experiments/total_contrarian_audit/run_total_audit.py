import pandas as pd
import numpy as np
import os

def run_total_audit():
    print("--- 🛡️ META STUDY: TOTAL CONTRARIAN AUDIT ---")
    
    path = "projects/nba_betting/data/oddsData.csv"
    if not os.path.exists(path):
        print("❌ Error: Data not found.")
        return

    df = pd.read_csv(path)
    # Clean Data
    df = df[df['total'] != 'NL']
    df['total'] = pd.to_numeric(df['total'], errors='coerce')
    df = df.dropna(subset=['total'])
    
    # Calculate Result
    df['actual_total'] = df['score'] + df['opponentScore']
    df['is_under'] = (df['actual_total'] < df['total']).astype(int)
    df['is_over'] = (df['actual_total'] > df['total']).astype(int)
    df['is_push'] = (df['actual_total'] == df['total']).astype(int)
    
    print(f"Loaded {len(df)} games with Totals.")
    
    # Define Bins
    bins = [0, 210, 220, 230, 240, 300]
    labels = ['<210', '210-220', '220-230', '230-240', '>240']
    df['total_bin'] = pd.cut(df['total'], bins=bins, labels=labels)
    
    # Analysis
    results = []
    
    print("\n[Under Hit Rates by Total Line]")
    print(f"{'BIN':<10} | {'GAMES':<6} | {'UNDER %':<8} | {'ROI (Blind Under)'}")
    print("-" * 45)
    
    for label in labels:
        subset = df[df['total_bin'] == label]
        n = len(subset)
        if n == 0: continue
        
        under_rate = subset['is_under'].mean()
        push_rate = subset['is_push'].mean()
        
        # ROI: Win * 0.91 - Loss * 1.0 (Ignoring pushes)
        # Effective Win Rate excluding pushes:
        decisive_games = subset[subset['is_push'] == 0]
        eff_under_rate = decisive_games['is_under'].mean()
        
        roi = (eff_under_rate * 0.91) - (1 - eff_under_rate)
        
        print(f"{label:<10} | {n:<6} | {under_rate:.1%}   | {roi:+.2%}")
        
        results.append({
            'bin': label,
            'n': n,
            'roi': roi
        })
        
    # Save Results
    with open("projects/nba_betting/experiments/total_contrarian_audit/results.txt", "w") as f:
        for r in results:
            f.write(f"Bin {r['bin']}: ROI {r['roi']:.4f}\n")

if __name__ == "__main__":
    run_total_audit()
