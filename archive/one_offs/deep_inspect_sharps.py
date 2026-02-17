import pandas as pd

def deep_inspect():
    print("--- 🕵️ DEEP INSPECTION OF SHARPS DATA ---")
    try:
        df = pd.read_parquet("projects/nba_betting/data/sharps_nba_data.parquet")
        
        # Search for Bulls vs Raptors in 2023
        # Teams might be IDs or Abbrevs.
        # IDs: CHI=1610612741, TOR=1610612761
        
        mask = (
            (df['home_team_id'].astype(str).str.contains('1610612741') | df['home_team_id'].astype(str).str.contains('1610612761')) & 
            (df['match_date'].astype(str).str.contains('2023'))
        )
        
        matches = df[mask]
        if not matches.empty:
            print(f"Found {len(matches)} Bulls/Raptors games in 2023.")
            # Print ALL columns for the first match found to manually hunt for odds
            row = matches.iloc[0]
            print("\n--- ROW DATA (First Match) ---")
            for col, val in row.items():
                print(f"{col}: {val}")
        else:
            print("No Bulls/Raptors games found in 2023 with simple ID search.")
            print("Sample IDs from dataset:")
            print(df[['home_team_id', 'away_team_id']].head())

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    deep_inspect()
