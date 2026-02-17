import pandas as pd
import numpy as np
import os

def run_seasonal_audit():
    print("--- 🗓️ META STUDY: SEASONAL EFFORT CURVE ---")
    
    path = "projects/nba_betting/data/oddsData.csv"
    if not os.path.exists(path):
        print("❌ Error: Data not found.")
        return

    df = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['date'])
    df = df[df['total'] != 'NL']
    df['total'] = pd.to_numeric(df['total'], errors='coerce')
    df = df.dropna(subset=['total'])
    
    # Calculate Over/Under Result
    df['actual_total'] = df['score'] + df['opponentScore']
    df['is_over'] = (df['actual_total'] > df['total']).astype(int)
    df['is_under'] = (df['actual_total'] < df['total']).astype(int)
    df['is_push'] = (df['actual_total'] == df['total']).astype(int)
    
    # Extract Month
    df['month'] = df['date'].dt.month
    
    # Map month numbers to names for readability
    month_map = {10: 'Oct', 11: 'Nov', 12: 'Dec', 1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'May', 6: 'Jun'}
    df['month_name'] = df['month'].map(month_map)
    
    # Sort order
    month_order = ['Oct', 'Nov', 'Dec', 'Jan', 'Feb', 'Mar', 'Apr']
    
    print(f"\n{'MONTH':<5} | {'GAMES':<6} | {'OVER %':<8} | {'UNDER %':<8} | {'STRATEGY ROI'}")
    print("-" * 65)
    
    results = []
    
    for m in month_order:
        subset = df[df['month_name'] == m]
        n = len(subset)
        if n == 0: continue
        
        over_rate = subset['is_over'].mean()
        under_rate = subset['is_under'].mean()
        push_rate = subset['is_push'].mean()
        
        # Determine best blind strategy for that month
        if over_rate > 0.5:
            strategy = "OVER"
            win_rate = over_rate / (1 - push_rate)
        else:
            strategy = "UNDER"
            win_rate = under_rate / (1 - push_rate)
            
        roi = (win_rate * 0.91) - (1 - win_rate)
        
        print(f"{m:<5} | {n:<6} | {over_rate:.1%}   | {under_rate:.1%}   | {strategy} {roi:+.2%}")
        
        results.append(f"{m}: Best={strategy}, ROI={roi:.4f}")

    # Append to Report
    with open("projects/nba_betting/experiments/seasonal_effort/REPORT.md", "a") as f:
        f.write(f"\n## 📊 Results (Executed {pd.Timestamp.now().date()})\n")
        f.write("Month | Best Strategy | ROI\n")
        f.write("--- | --- | ---\n")
        for r in results:
            parts = r.split(',')
            f.write(f"{parts[0]} | {parts[1].split('=')[1]} | {parts[2].split('=')[1]}\n")

if __name__ == "__main__":
    run_seasonal_audit()
