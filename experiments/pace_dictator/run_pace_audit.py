import pandas as pd
import numpy as np
import os

def run_pace_audit():
    print("--- 🐢 EXPERIMENT: PACE DICTATOR ---")
    
    # 1. Load Data
    raw_path = "projects/nba_betting/data/raw_games_2015_2024.csv"
    odds_path = "projects/nba_betting/data/oddsData.csv"
    if not os.path.exists(raw_path): return

    raw = pd.read_csv(raw_path)
    odds = pd.read_csv(odds_path)
    
    # 2. Calculate Pace (Rolling)
    raw['GAME_DATE'] = pd.to_datetime(raw['GAME_DATE'])
    raw = raw.sort_values(['TEAM_ID', 'GAME_DATE'])
    
    # Approx Pace = FGA + 0.44*FTA + TOV
    raw['POSS'] = raw['FGA'] + 0.44 * raw['FTA'] + raw['TOV']
    # Normalize to 48 mins (some games OT)
    raw['PACE'] = (raw['POSS'] / raw['MIN']) * 240 # 240 mins total? No, MIN is team total (240).
    # MIN column usually 240.
    raw['PACE_48'] = (raw['POSS'] / raw['MIN']) * 240
    
    raw['ROLLING_PACE'] = raw.groupby('TEAM_ID')['PACE_48'].transform(lambda x: x.shift(1).rolling(10).mean())
    
    # 3. Merge to get Matchup Paces
    # We need Home Pace and Away Pace.
    # Raw has 2 rows per game. Pivot?
    
    raw['IS_HOME'] = raw['MATCHUP'].apply(lambda x: 1 if 'vs.' in x else 0)
    
    home = raw[raw['IS_HOME'] == 1][['GAME_ID', 'GAME_DATE', 'TEAM_ABBREVIATION', 'ROLLING_PACE', 'PTS']].rename(columns={'TEAM_ABBREVIATION': 'home_team', 'ROLLING_PACE': 'pace_h', 'PTS': 'pts_h'})
    away = raw[raw['IS_HOME'] == 0][['GAME_ID', 'TEAM_ABBREVIATION', 'ROLLING_PACE', 'PTS']].rename(columns={'TEAM_ABBREVIATION': 'away_team', 'ROLLING_PACE': 'pace_a', 'PTS': 'pts_a'})
    
    games = home.merge(away, on='GAME_ID')
    games['total_score'] = games['pts_h'] + games['pts_a']
    
    # 4. Merge Odds (Total Line)
    odds['date'] = pd.to_datetime(odds['date'])
    # Merge on Date + Home Team
    # Odds csv names: 'date', 'team' (home if 'vs')
    odds_home = odds[odds['home/visitor'] == 'vs'].copy()
    
    # Map Raw Abbr to Odds Team Name
    team_map = {
        'ATL': 'Atlanta', 'BOS': 'Boston', 'BKN': 'Brooklyn', 'CHA': 'Charlotte',
        'CHI': 'Chicago', 'CLE': 'Cleveland', 'DAL': 'Dallas', 'DEN': 'Denver',
        'DET': 'Detroit', 'GSW': 'Golden State', 'HOU': 'Houston', 'IND': 'Indiana',
        'LAC': 'LA Clippers', 'LAL': 'LA Lakers', 'MEM': 'Memphis', 'MIA': 'Miami',
        'MIL': 'Milwaukee', 'MIN': 'Minnesota', 'NOP': 'New Orleans', 'NYK': 'New York',
        'OKC': 'Oklahoma City', 'ORL': 'Orlando', 'PHI': 'Philadelphia', 'PHX': 'Phoenix',
        'POR': 'Portland', 'SAC': 'Sacramento', 'SAS': 'San Antonio', 'TOR': 'Toronto',
        'UTA': 'Utah', 'WAS': 'Washington'
    }
    
    games['home_team_full'] = games['home_team'].map(team_map)
    
    final = games.merge(odds_home[['date', 'team', 'total']], left_on=['GAME_DATE', 'home_team_full'], right_on=['date', 'team'])
    
    final['total'] = pd.to_numeric(final['total'], errors='coerce')
    final = final.dropna(subset=['total', 'pace_h', 'pace_a'])
    
    # 5. Identify Clashes
    # Fast > 102, Slow < 98 (adjust for era?)
    # Let's use Quartiles relative to that season
    # Or just raw Gap.
    final['pace_gap'] = abs(final['pace_h'] - final['pace_a'])
    
    # Strategy: High Gap (> 6.0)
    clashes = final[final['pace_gap'] > 6.0]
    
    # Check Under
    clashes['is_under'] = (clashes['total_score'] < clashes['total']).astype(int)
    
    n = len(clashes)
    wins = clashes['is_under'].sum()
    rate = wins / n
    roi = (rate * 0.91) - (1 - rate)
    
    print(f"\n[Scenario: Pace Clash (Gap > 6.0)]")
    print(f"Sample Size: {n}")
    print(f"Under Rate: {rate:.2%}")
    print(f"ROI: {roi:+.2%}")
    
    with open("projects/nba_betting/experiments/pace_dictator/REPORT.md", "a") as f:
        f.write(f"\n## 📊 Results (Gap > 6.0)\n")
        f.write(f"*   **Sample Size:** {n}\n")
        f.write(f"*   **Under Rate:** {rate:.2%}\n")
        f.write(f"*   **ROI:** {roi:+.2%}\n")
        if roi > 0: f.write("✅ **VERDICT:** Edge Found.\n")
        else: f.write("❌ **VERDICT:** No Edge.\n")

if __name__ == "__main__":
    run_pace_audit()
