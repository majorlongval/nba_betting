import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import os

def generate_roi_performance_curve_v2():
    print("--- 📊 RE-GENERATING DUAL-AXIS VISUALIZATION ---")
    
    # 1. Setup Data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    h = df[['GAME_DATE_home', 'TEAM_ID_home', 'PTS_home', 'FGA_home', 'PLUS_MINUS_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id', 'PTS_home': 'pts', 'FGA_home': 'fga', 'PLUS_MINUS_home': 'pm'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away', 'PTS_away', 'FGA_away', 'PLUS_MINUS_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'PTS_away': 'pts', 'FGA_away': 'fga', 'PLUS_MINUS_away': 'pm'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    flat['r_pm'] = flat.groupby('id')['pm'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['r_eff'] = flat.groupby('id')['pts'].transform(lambda x: x.shift(1).rolling(10).mean()) / flat.groupby('id')['fga'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    df = df.merge(flat[['date_str', 'id', 'r_pm', 'r_eff']], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'r_pm': 'h_pm', 'r_eff': 'h_eff'})
    df = df.merge(flat[['date_str', 'id', 'r_pm', 'r_eff']], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'r_pm': 'a_pm', 'r_eff': 'a_eff'})
    df['TARGET'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    features = ['h_pm', 'a_pm', 'h_eff', 'a_eff']
    df = df.dropna(subset=features)
    
    train_df = df.iloc[:-1000]
    test_df = df.iloc[-1000:]
    rf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
    rf.fit(train_df[features], train_df['TARGET'])
    probs = rf.predict_proba(test_df[features])[:, 1]
    
    # 2. Metrics Calculation
    thresholds = np.linspace(0.5, 0.75, 30)
    precisions = []
    rois = []
    volumes = []
    odds = 1.91
    
    for t in thresholds:
        preds = (probs > t).astype(int)
        vol_count = sum(preds)
        if vol_count > 10:
            actuals = test_df['TARGET'][preds == 1]
            win_rate = actuals.mean()
            # Simple ROI: (Profit / Risk) * 100
            total_profit = (actuals * odds).sum() - vol_count
            roi = (total_profit / vol_count) * 100
            
            precisions.append(win_rate)
            rois.append(roi)
            volumes.append(vol_count / 1000 * 100)

    # 3. Plotting with explicit separation
    fig, ax1 = plt.subplots(figsize=(12, 7))

    # Axis 1: Precision
    lns1 = ax1.plot(volumes, precisions, marker='o', color='royalblue', linewidth=2, label='Precision (Win %)')
    ax1.set_xlabel('Betting Volume (% of Slate)', fontsize=12)
    ax1.set_ylabel('Precision (Win Rate)', color='royalblue', fontsize=12)
    ax1.tick_params(axis='y', labelcolor='royalblue')
    ax1.axhline(y=0.524, color='gray', linestyle='--', alpha=0.6, label='Breakeven Win Rate')

    # Axis 2: ROI
    ax2 = ax1.twinx()  
    lns2 = ax2.plot(volumes, rois, marker='s', color='forestgreen', linewidth=2, label='Projected ROI %')
    ax2.set_ylabel('Projected ROI %', color='forestgreen', fontsize=12)
    ax2.tick_params(axis='y', labelcolor='forestgreen')
    ax2.axhline(y=0, color='red', linestyle='-', alpha=0.3)

    # Legend handling
    labs = [l.get_label() for l in lns1 + lns2]
    ax1.legend(lns1 + lns2, labs, loc='upper left', frameon=True, shadow=True)

    plt.title('Master Brain Performance: Precision & ROI vs. Volume', fontsize=14, fontweight='bold')
    ax1.grid(True, which='both', linestyle=':', alpha=0.5)
    fig.tight_layout()
    
    plot_path = "projects/nba_betting/revenue_performance_v2.png"
    plt.savefig(plot_path)
    print(f"✅ Enhanced plot saved to {plot_path}")

if __name__ == "__main__":
    generate_roi_performance_curve_v2()
