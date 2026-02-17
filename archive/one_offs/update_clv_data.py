import pandas as pd
import os

def update_clv():
    path = "projects/nba_betting/data/betting_log.csv"
    if not os.path.exists(path):
        return
        
    df = pd.read_csv(path)
    
    if 'Closing_Odds' not in df.columns:
        df['Closing_Odds'] = df['Odds'] # Initialize
        
    # Update Feb 9 bets
    # UTA@MIA: MIA closed at -250 (1.40)
    # DET@CHA: CHA closed at +114 (2.14)
    
    mask_mia = (df['Date'] == '2026-02-09') & (df['Selection'] == 'MIA')
    df.loc[mask_mia, 'Closing_Odds'] = 1.40
    
    mask_cha = (df['Date'] == '2026-02-09') & (df['Selection'] == 'CHA')
    df.loc[mask_cha, 'Closing_Odds'] = 2.14
    
    df.to_csv(path, index=False)
    print("✅ Closing Odds updated for Feb 9.")

if __name__ == "__main__":
    update_clv()
