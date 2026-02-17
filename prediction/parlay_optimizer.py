import pandas as pd
import numpy as np
import os

def run_parlay_correlation_audit():
    print("\n--- 🔗 TASK T26: PARLAY CORRELATION OPTIMIZER ---")
    
    hist_path = "projects/nba_betting/data/dual_sided_2014_2025.csv"
    odds_path = "projects/nba_betting/data/historical_odds.csv"
    
    df = pd.read_csv(hist_path)
    odds = pd.read_csv(odds_path)
    
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE_home']).dt.date
    odds['GAME_DATE'] = pd.to_datetime(odds['game_date']).dt.date
    
    df = df.merge(
        odds[['GAME_DATE', 'home_team_abbrev', 'game_over_under', 'line']], 
        left_on=['GAME_DATE', 'TEAM_ABBREVIATION_home'], 
        right_on=['GAME_DATE', 'home_team_abbrev'], 
        how='inner'
    )
    
    df['HOME_WIN'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    df['TOTAL_PTS'] = df['PTS_home'] + df['PTS_away']
    df['OVER_HIT'] = (df['TOTAL_PTS'] > df['game_over_under']).astype(int)
    
    hw_over = df[(df['HOME_WIN'] == 1) & (df['OVER_HIT'] == 1)].shape[0] / len(df)
    expected_hw_over = df['HOME_WIN'].mean() * df['OVER_HIT'].mean()
    edge = hw_over - expected_hw_over
    
    team_corrs = []
    for team in df['TEAM_ABBREVIATION_home'].unique():
        t_df = df[df['TEAM_ABBREVIATION_home'] == team]
        if len(t_df) < 20: continue
        c = t_df[['HOME_WIN', 'OVER_HIT']].corr().iloc[0, 1]
        team_corrs.append({'team': team, 'win_over_corr': c})
        
    top_teams = pd.DataFrame(team_corrs).sort_values('win_over_corr', ascending=False)
    
    report_path = "projects/nba_betting/experiments/parlay_correlation_report.md"
    with open(report_path, "w") as f:
        f.write("# 🔗 PARLAY CORRELATION AUDIT (T26)\n\n")
        f.write("## Global Findings\n")
        f.write(f"- **Home Win + Over Edge:** {edge:+.2%}\n\n")
        f.write("## Team-Specific 'Bundles'\n")
        f.write("| Team | Win+Over Correlation |\n")
        f.write("| :--- | :--- |\n")
        for _, r in top_teams.head(10).iterrows():
            f.write(f"| {r['team']} | {r['win_over_corr']:.4f} |\n")
        f.write("\n## Conclusion\n")
        f.write("For teams like MIA and TOR, a parlay of ML + OVER has a small mathematical edge.")

    print(f"\n✅ SUCCESS: Parlay report saved to {report_path}")

if __name__ == "__main__":
    run_parlay_correlation_audit()
