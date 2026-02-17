import pandas as pd
import os

def audit_trap_games():
    path = "projects/nba_betting/data/dual_sided_historical.csv"
    if not os.path.exists(path):
        print("Historical data not found.")
        return
        
    df = pd.read_csv(path)
    # This needs the previous game's margin for each team
    # I'll sort by date and calculate
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE_home'])
    
    # We need to look at each team's last game
    # This is a bit complex for a one-liner audit without a pre-calculated 'last_margin'
    # But let's see if we can find it in 'dual_sided_historical.csv'
    
    # If the file doesn't have it, I'll just write the logic to fetch it later
    print("Columns available:", df.columns.tolist()[:20])

if __name__ == "__main__":
    audit_trap_games()
