import pandas as pd
import numpy as np

def analyze_rest_edge_tonight():
    print("--- 🏀 NBA WAR ROOM: TONIGHT'S REST & SPECIALIST AUDIT ---")
    
    # 1. Load Data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_2026.csv")
    
    # 2. Identify Rest/B2B for EVERY team
    h = df[['GAME_DATE_home', 'TEAM_ID_home', 'TEAM_ABBREVIATION_home']].copy()
    h.columns = ['date', 'id', 'abbr']
    a = df[['GAME_DATE_away', 'TEAM_ID_away', 'TEAM_ABBREVIATION_away']].copy()
    a.columns = ['date', 'id', 'abbr']
    
    flat = pd.concat([h, a])
    flat['date'] = pd.to_datetime(flat['date'])
    flat = flat.sort_values(['id', 'date'])
    
    # Group by ID and calculate diff in days
    flat['rest'] = flat.groupby('id')['date'].diff().dt.days
    flat['is_b2b'] = flat['rest'] == 1
    
    # 3. Map back to tonight's games
    tonight_teams = ['NOP', 'CHA', 'PHI', 'LAC', 'HOU', 'IND', 'MIN', 'MEM']
    
    print("\n[Rest & B2B Status]")
    for t in tonight_teams:
        status = flat[flat['abbr'] == t].tail(1)
        if not status.empty:
            rest_val = status['rest'].values[0]
            b2b_val = "B2B" if status['is_b2b'].values[0] else f"{rest_val} Days Rest"
            print(f"- {t}: {b2b_val}")

if __name__ == "__main__":
    analyze_rest_edge_tonight()
