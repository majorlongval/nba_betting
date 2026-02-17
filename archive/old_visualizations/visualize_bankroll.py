import pandas as pd
import matplotlib.pyplot as plt
import os

def visualize_bankroll():
    print("--- 🏀 TASK T40: VISUALIZING BANKROLL EVOLUTION ---")
    log_path = "projects/nba_betting/data/betting_log.csv"
    if not os.path.exists(log_path):
        return
        
    df = pd.read_csv(log_path)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')
    
    # Starting bankroll (Initial deposit or first point in log)
    # Let's assume bankroll started at $100 before the log, or just track PnL
    df['Cumulative_PnL'] = df['Profit_Loss'].cumsum()
    
    plt.figure(figsize=(10, 6))
    plt.plot(df['Date'], df['Cumulative_PnL'], marker='o', linestyle='-', color='green')
    plt.title('NBA War Room: Cumulative PnL Evolution')
    plt.xlabel('Date')
    plt.ylabel('Profit/Loss ($)')
    plt.grid(True, alpha=0.3)
    plt.axhline(0, color='black', lw=1)
    
    out_path = "projects/nba_betting/bankroll_evolution.png"
    plt.savefig(out_path)
    print(f"✅ Success! Plot saved to {out_path}")

if __name__ == "__main__":
    visualize_bankroll()
