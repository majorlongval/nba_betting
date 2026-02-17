import pandas as pd
import numpy as np
import os

def run_fatigue_audit():
    print("--- 💤 META STUDY: FATIGUE PRICE AUDIT ---")
    
    # 1. Load Data
    path = "projects/nba_betting/data/oddsData.csv"
    if not os.path.exists(path):
        print("❌ Error: Data not found.")
        return

    df = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['date'])
    
    # Filter valid spreads
    df = df[df['spread'] != 'NL']
    df['spread'] = pd.to_numeric(df['spread'], errors='coerce')
    df = df.dropna(subset=['spread'])
    
    print(f"Loaded {len(df)} games for fatigue analysis.")

    # 2. Calculate Rest & Sequences
    # We need a linear view of every team's schedule.
    # The dataset has rows like: [Date, Team, Opponent, Score, Spread...]
    # This is perfect. We sort by Team, then Date.
    
    df = df.sort_values(['team', 'date'])
    
    # Calculate Days Since Last Game
    df['prev_date'] = df.groupby('team')['date'].shift(1)
    df['days_rest'] = (df['date'] - df['prev_date']).dt.days - 1
    
    # Calculate "3-in-4"
    # Logic: Date(i) - Date(i-2) <= 3 days means:
    # Day 1: Game, Day 2: Game, Day 3: Rest, Day 4: Game (3 games in 4 days)
    # OR Day 1: Game, Day 2: Rest, Day 3: Game, Day 4: Game.
    df['date_minus_2'] = df.groupby('team')['date'].shift(2)
    df['span_3_games'] = (df['date'] - df['date_minus_2']).dt.days
    df['is_3_in_4'] = df['span_3_games'] <= 3
    
    # 3. Define Strategy: FADE the Tired Team
    # We need to know if the Tired Team Covered.
    
    # "Spread" in this dataset: usually relative to the row's 'team'.
    # Let's verify logic:
    # If Team A score > Opponent Score + Spread? No, usually Score + Spread > Opponent.
    # Let's use the Margin.
    # Margin = TeamScore - OppScore.
    # Cover = Margin + Spread > 0.
    
    df['margin'] = df['score'] - df['opponentScore']
    df['covered'] = (df['margin'] + df['spread']) > 0
    
    # 4. Analysis: 3-in-4 Scenario
    tired_games = df[df['is_3_in_4'] == True]
    
    print(f"\n[Scenario: Team playing 3rd game in 4 nights]")
    print(f"Sample Size: {len(tired_games)} instances")
    
    # Win Rate of the TIRED team covering
    cover_rate_tired = tired_games['covered'].mean()
    
    # Strategy: FADE them. (Bet on Opponent)
    # If Tired Team covers 45%, Fading them wins 55%.
    fade_win_rate = 1.0 - cover_rate_tired
    
    # ROI Calculation (Standard -110 odds / 1.91 decimal)
    # Profit = (Stake * 0.91 * Wins) - (Stake * 1.0 * Losses)
    # ROI = Profit / Total_Stake
    roi = (fade_win_rate * 0.91) - (1 - fade_win_rate)
    
    print(f"Tired Team Cover Rate: {cover_rate_tired:.1%}")
    print(f"Fade Strategy Win Rate:  {fade_win_rate:.1%}")
    print(f"Fade Strategy ROI:       {roi:+.2%}")
    
    # 5. Analysis: Back-to-Back (0 Rest)
    b2b_games = df[df['days_rest'] == 0]
    cover_rate_b2b = b2b_games['covered'].mean()
    fade_win_rate_b2b = 1.0 - cover_rate_b2b
    roi_b2b = (fade_win_rate_b2b * 0.91) - (1 - fade_win_rate_b2b)
    
    print(f"\n[Scenario: Team playing on 0 Days Rest (B2B)]")
    print(f"Sample Size: {len(b2b_games)} instances")
    print(f"Tired Team Cover Rate: {cover_rate_b2b:.1%}")
    print(f"Fade Strategy Win Rate:  {fade_win_rate_b2b:.1%}")
    print(f"Fade Strategy ROI:       {roi_b2b:+.2%}")

    # Write results to file for the user
    with open("projects/nba_betting/experiments/fatigue_audit/results.txt", "w") as f:
        f.write(f"3-in-4 ROI: {roi:.4f}\n")
        f.write(f"B2B ROI: {roi_b2b:.4f}\n")

if __name__ == "__main__":
    run_fatigue_audit()
