import pandas as pd
import numpy as np
import pickle

def simulate_1_4_kelly_kaggle_actual():
    print("--- 🏛️ JARVIS SIMULATION: 1/4 KELLY ON UNTOUCHED KAGGLE ODDS ---")
    
    # 1. Load ML Model
    with open('projects/nba_betting/models/moneyline_win_prob_v1.pkl', 'rb') as f:
        model = pickle.load(f)
    
    # 2. Load Pro Dataset (Features)
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    
    # 3. Load Kaggle Odds
    kaggle = pd.read_csv("projects/nba_betting/data/oddsData.csv")
    kaggle['date'] = pd.to_datetime(kaggle['date'])
    
    # Filter Kaggle for Home games to get unique match events
    kaggle_home = kaggle[kaggle['home/visitor'] == 'vs'].copy()
    
    # 4. Map Team Names (Kaggle names to NBA abbreviations)
    team_map = {
        'Atlanta': 'ATL', 'Boston': 'BOS', 'Brooklyn': 'BKN', 'Charlotte': 'CHA',
        'Chicago': 'CHI', 'Cleveland': 'CLE', 'Dallas': 'DAL', 'Denver': 'DEN',
        'Detroit': 'DET', 'Golden State': 'GSW', 'Houston': 'HOU', 'Indiana': 'IND',
        'LA Clippers': 'LAC', 'LA Lakers': 'LAL', 'Memphis': 'MEM', 'Miami': 'MIA',
        'Milwaukee': 'MIL', 'Minnesota': 'MIN', 'New Orleans': 'NOP', 'New York': 'NYK',
        'Oklahoma City': 'OKC', 'Orlando': 'ORL', 'Philadelphia': 'PHI', 'Phoenix': 'PHX',
        'Portland': 'POR', 'Sacramento': 'SAC', 'San Antonio': 'SAS', 'Toronto': 'TOR',
        'Utah': 'UTA', 'Washington': 'WAS'
    }
    kaggle_home['team_abbrev'] = kaggle_home['team'].map(team_map)
    kaggle_home['opp_abbrev'] = kaggle_home['opponent'].map(team_map)
    
    # 5. Merge
    # We match on Date and Home Team
    merged = df.merge(kaggle_home[['date', 'team_abbrev', 'moneyLine', 'opponentMoneyLine']], 
                     left_on=['GAME_DATE', 'TEAM_ABBREVIATION_HOME'], 
                     right_on=['date', 'team_abbrev'], how='inner')
    
    # 6. Filter for HOLDOUT (Audit Season - Last 20% of original dataset)
    # Our original audit season started around March 2023. 
    # Let's see what the overlap is.
    split_date = df.iloc[int(len(df) * 0.8)]['GAME_DATE']
    holdout_df = merged[merged['GAME_DATE'] >= split_date].copy()
    
    if len(holdout_df) == 0:
        print(f"Warning: No overlap between Kaggle data (ends Jan 2023) and Audit period (starts {split_date.date()}).")
        print("Falling back to simulated audit on the most recent 500 games in the merged set...")
        holdout_df = merged.tail(500).copy()

    # 7. Predictive Step
    base_stats = ['PTS', 'FG_PCT', 'FG3_PCT', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'PLUS_MINUS']
    features = [f'{s}_DIFF_ROLL10' for s in base_stats]
    for s in base_stats:
        holdout_df[f'{s}_DIFF_ROLL10'] = holdout_df[f'{s}_ROLL10_HOME'] - holdout_df[f'{s}_ROLL10_AWAY']
    
    holdout_df['TARGET_WIN'] = (holdout_df['PLUS_MINUS_HOME'] > 0).astype(int)
    holdout_df = holdout_df.dropna(subset=features + ['TARGET_WIN'])
    holdout_df['win_prob'] = model.predict_proba(holdout_df[features])[:, 1]
    
    # 8. Simulation
    initial_bankroll = 100.0
    bankroll = initial_bankroll
    fractional_kelly = 0.25
    history = []
    
    def convert_ml_to_decimal(ml):
        if ml > 0:
            return (ml / 100) + 1
        else:
            return (100 / abs(ml)) + 1

    for _, game in holdout_df.iterrows():
        p = game['win_prob']
        # Moneyline odds for Home Team
        odds = convert_ml_to_decimal(game['moneyLine'])
        
        b = odds - 1
        q = 1 - p
        f_star = (b * p - q) / b
        
        if f_star > 0:
            # 1/4 Kelly with 2% safety cap
            stake_pct = min(f_star * fractional_kelly, 0.02)
            stake = bankroll * stake_pct
            
            if game['TARGET_WIN'] == 1:
                bankroll += stake * (odds - 1)
            else:
                bankroll -= stake
        history.append(bankroll)

    print(f"Simulation Period: {holdout_df['GAME_DATE'].min().date()} to {holdout_df['GAME_DATE'].max().date()}")
    print(f"Games Analyzed: {len(holdout_df)}")
    print(f"Starting Bankroll: ${initial_bankroll:.2f}")
    print(f"Ending Bankroll: ${bankroll:.2f}")
    print(f"Total ROI: {((bankroll - initial_bankroll) / initial_bankroll) * 100:.1f}%")
    print(f"Max Drawdown: ${min(history):.2f}")

if __name__ == "__main__":
    simulate_1_4_kelly_kaggle_actual()
