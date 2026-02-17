import pandas as pd
import numpy as np
import os

def spread_to_moneyline(spread):
    """
    Converts a Spread Line to an approximate Moneyline (Decimal Odds).
    Based on standard Vegas pricing distributions.
    """
    if spread is None or np.isnan(spread): return 1.91
    
    # SPREAD TO ML TABLE (Approximate)
    # Negative spread = Favorite = Lower Odds (e.g. 1.50)
    # Positive spread = Underdog = Higher Odds (e.g. 2.50)
    
    # Key: Spread | Favorite ML (Decimal) | Underdog ML (Decimal)
    lookup = {
        0.0: 1.91,
        0.5: 1.87, 1.0: 1.83, 1.5: 1.76, 2.0: 1.71, 2.5: 1.67,
        3.0: 1.63, 3.5: 1.57, 4.0: 1.53, 4.5: 1.48, 5.0: 1.44,
        5.5: 1.40, 6.0: 1.36, 6.5: 1.33, 7.0: 1.30, 7.5: 1.28,
        8.0: 1.25, 8.5: 1.22, 9.0: 1.20, 9.5: 1.18, 10.0: 1.16,
        11.0: 1.12, 12.0: 1.10, 13.0: 1.08, 14.0: 1.06, 15.0: 1.05
    }
    
    abs_spread = abs(spread)
    
    # Find closest key
    closest_key = min(lookup.keys(), key=lambda k: abs(k - abs_spread))
    base_ml = lookup[closest_key]
    
    if spread < 0: # Home is Favorite
        return base_ml
    else: # Home is Underdog (so we calculate the "Dog Price")
        # Converting Favorite ML to Dog ML (approx No Juice for audit simplicity, or standard juice)
        # Standard: 1.91 vs 1.91. 
        # If Fav is 1.50 (-200), Dog is roughly 2.65 (+165).
        # Formula: DogOdds = 1 + (1 / (1/FavOdds - Juice)) ... complicated.
        # Simple inversion:
        prob = 1 / base_ml
        dog_prob = 1 - prob
        return round(1 / dog_prob, 2)

def build_unified_dataset():
    print("--- 🏗️ PROJECT MANHATTAN: DATA LOADER ---")
    
    input_path = "projects/nba_betting/data/merged_stats_odds.csv"
    if not os.path.exists(input_path):
        print(f"❌ Error: {input_path} not found. Run merge_odds.py first.")
        return

    df = pd.read_csv(input_path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    
    print(f"Loaded {len(df)} games from unified history.")
    
    # 1. Create Synthetic Moneyline (The "Audit Patch")
    print("Generating Synthetic Moneylines for ROI auditing...")
    df['SYNTHETIC_ML_HOME'] = df['SPREAD_LINE'].apply(spread_to_moneyline)
    
    # Logic: If Home is 1.50, Away is ~2.60. 
    # Helper to flip odds for the away column
    def get_opposing_odds(home_odds):
        if home_odds == 1.91: return 1.91
        # Remove vigorish roughly? Or just pure inverse for simplicity
        # Prob = 1/odds. 
        p = 1/home_odds
        q = 1 - p
        # Add a tiny "synthetic vig" of 2.5% to q to be realistic?
        # Let's keep it pure probability for the brain, apply vig in the Kelly calc.
        return round(1/q, 2)

    df['SYNTHETIC_ML_AWAY'] = df['SYNTHETIC_ML_HOME'].apply(get_opposing_odds)
    
    # 2. The Great Split (Safety Protocol)
    # 2023-24 Season started Oct 24, 2023.
    audit_start_date = pd.to_datetime("2023-10-01")
    
    train_df = df[df['GAME_DATE'] < audit_start_date].copy()
    audit_df = df[df['GAME_DATE'] >= audit_start_date].copy()
    
    print(f"\n📊 SPLIT REPORT:")
    print(f"   - Training Ground (2015-2023): {len(train_df)} games")
    print(f"   - 🔒 The Vault (2023-2024):    {len(audit_df)} games (Held out)")
    
    # 3. Save
    output_dir = "projects/nba_betting/experiments/unified_brain/data"
    train_path = f"{output_dir}/train_v16.csv"
    audit_path = f"{output_dir}/audit_v16.csv"
    
    train_df.to_csv(train_path, index=False)
    audit_df.to_csv(audit_path, index=False)
    
    print(f"\n✅ SUCCESS: Datasets serialized to {output_dir}")

if __name__ == "__main__":
    build_unified_dataset()
