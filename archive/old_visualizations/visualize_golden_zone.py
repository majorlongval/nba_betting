import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import os

def generate_revenue_growth_visualization():
    print("--- 📊 GENERATING TOTAL REVENUE GROWTH CURVE ---")
    
    # 1. Setup Data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    h = df[['GAME_DATE_home', 'TEAM_ID_home', 'PTS_home', 'FGA_home', 'PLUS_MINUS_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id', 'PTS_home': 'pts', 'FGA_home': 'fga', 'PLUS_MINUS_home': 'margin'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away', 'PTS_away', 'FGA_away', 'PLUS_MINUS_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'PTS_away': 'pts', 'FGA_away': 'fga', 'PLUS_MINUS_away': 'margin'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    flat['r_pm'] = flat.groupby('id')['margin'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['r_eff'] = flat.groupby('id')['pts'].transform(lambda x: x.shift(1).rolling(10).mean()) / flat.groupby('id')['fga'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    df = df.merge(flat[['date_str', 'id', 'r_pm', 'r_eff']], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'r_pm': 'h_pm', 'r_eff': 'h_eff'})
    df = df.merge(flat[['date_str', 'id', 'r_pm', 'r_eff']], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'r_pm': 'a_pm', 'r_eff': 'a_eff'})
    df['TARGET'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    features = ['h_pm', 'a_pm', 'h_eff', 'a_eff']
    df = df.dropna(subset=features)
    
    test_df = df.iloc[-1000:].copy()
    train_df = df.iloc[:-1000]
    rf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
    rf.fit(train_df[features], train_df['TARGET'])
    test_df['prob'] = rf.predict_proba(test_df[features])[:, 1]
    
    # 2. Metrics Calculation
    thresholds = np.linspace(0.5, 0.72, 50)
    precisions = []
    total_profits = []
    volumes = []
    odds = 1.91
    
    for t in thresholds:
        matches = test_df[test_df['prob'] > t]
        vol_count = len(matches)
        if vol_count > 10:
            win_rate = matches['TARGET'].mean()
            # Net Profit: Total Payout - Total Risk (assuming flat $5 bet for comparison)
            profit = (matches['TARGET'] * 5 * odds).sum() - (vol_count * 5)
            
            precisions.append(win_rate)
            total_profits.append(profit)
            volumes.append(vol_count / 1000 * 100)

    # 3. Plotting with TWO DISTINCT CURVES
    fig, ax1 = plt.subplots(figsize=(12, 7))

    # Curve 1: Precision
    color1 = 'tab:blue'
    ax1.set_xlabel('Volume (% of Total Slate)', fontsize=12)
    ax1.set_ylabel('Precision (Win %)', color=color1, fontsize=12)
    ax1.plot(volumes, precisions, marker='o', color=color1, label='Precision (Win %)', linewidth=2)
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.axhline(y=0.524, color='black', linestyle='--', alpha=0.3, label='Breakeven')

    # Curve 2: Total Net Profit ($)
    ax2 = ax1.twinx()  
    color2 = 'tab:orange'
    ax2.set_ylabel('Total Net Profit ($ per 1000 games)', color=color2, fontsize=12)
    ax2.plot(volumes, total_profits, marker='s', color=color2, label='Total Net Profit ($)', linewidth=3)
    ax2.tick_params(axis='y', labelcolor=color2)
    ax2.axhline(y=0, color='red', linestyle='-', alpha=0.2)

    # Legends
    fig.legend(loc="upper left", bbox_to_anchor=(0.1, 0.9))

    plt.title('THE GOLDEN ZONE: Precision vs. Total Revenue', fontsize=14, fontweight='bold')
    ax1.grid(True, linestyle=':', alpha=0.6)
    fig.tight_layout()
    
    plot_path = "projects/nba_betting/golden_zone_revenue.png"
    plt.savefig(plot_path)
    print(f"✅ Total Revenue graph saved to {plot_path}")

if __name__ == "__main__":
    generate_revenue_growth_visualization()
