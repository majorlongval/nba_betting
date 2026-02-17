import pandas as pd

def inspect_sharps():
    print("--- 🕵️ INSPECTING SHARPS RESEARCH DATASET ---")
    try:
        df = pd.read_parquet("projects/nba_betting/data/sharps_nba_data.parquet")
        print(f"Rows: {len(df)}")
        print(f"Columns: {df.columns.tolist()}")
        
        # Check Date Range
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            print(f"Date Range: {df['date'].min()} to {df['date'].max()}")
        elif 'game_date' in df.columns:
            df['game_date'] = pd.to_datetime(df['game_date'])
            print(f"Date Range: {df['game_date'].min()} to {df['game_date'].max()}")
            
        # Check for Odds Columns
        odds_cols = [c for c in df.columns if 'odds' in c.lower() or 'line' in c.lower() or 'ml' in c.lower() or 'spread' in c.lower()]
        print(f"Odds-related Columns: {odds_cols}")
        
        # Sample of Odds Data
        if odds_cols:
            print("\nSample Data (Last 5 Rows):")
            print(df[['date'] + odds_cols].tail(5) if 'date' in df.columns else df[odds_cols].tail(5))
            
    except Exception as e:
        print(f"Error reading parquet: {e}")

if __name__ == "__main__":
    inspect_sharps()
