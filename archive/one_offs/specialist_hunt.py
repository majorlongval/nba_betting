import pandas as pd
import numpy as np

# Load data
df = pd.read_csv('projects/nba_betting/data/merged_stats_odds.csv')
df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])

# Feature Engineering
df = df.sort_values(['TEAM_ID', 'GAME_DATE'])
df['Days Rest'] = df.groupby('TEAM_ID')['GAME_DATE'].diff().dt.days
df['B2B'] = df['Days Rest'] == 1
df['Offensive Rating'] = df['PTS'] / (df['FGA'] + 0.44 * df['FTA'] + df['TOV'])

# Identify Home/Away and Opponent
df['Is_Home'] = df['MATCHUP'].str.contains('vs.')

# The merge failed likely because game_id was not matching perfectly
# Let's use a more robust way to find the opponent.
# For each game (date + matchup), we should have two rows.
# "ATL vs. DEN" means ATL is home, DEN is away.
# The opponent row for ATL would have "DEN @ ATL".
# We can extract the opponent abbreviation.

def get_opponent_abbr(matchup):
    # Matchup is like "CLE vs. BOS" or "CLE @ BOS"
    # We want the second team
    parts = matchup.split()
    return parts[2]

df['Opponent_Abbr'] = df['MATCHUP'].apply(get_opponent_abbr)
df['TEAM_ABBREVIATION'] = df['TEAM_ABBREVIATION'].str.strip()
df['Opponent_Abbr'] = df['Opponent_Abbr'].str.strip()

print(f"Sample Opponent_Abbr: {df['Opponent_Abbr'].unique()[:5]}")
print(f"Sample TEAM_ABBREVIATION: {df['TEAM_ABBREVIATION'].unique()[:5]}")

merged = df.merge(df, left_on=['GAME_DATE', 'Opponent_Abbr'], right_on=['GAME_DATE', 'TEAM_ABBREVIATION'], suffixes=('', '_opp'))

merged['Covered'] = (merged['PLUS_MINUS'] + merged['SPREAD_LINE']) > 0

print(f"Total merged rows: {len(merged)}")

# Specialist 1: B2B Punisher
b2b_punisher_mask = (merged['B2B'] == False) & (merged['B2B_opp'] == True)
b2b_punisher_df = merged[b2b_punisher_mask]
b2b_punisher_precision = b2b_punisher_df['Covered'].mean()
print(f"B2B Punisher: {len(b2b_punisher_df)} samples, {b2b_punisher_precision:.2%}")

# Specialist 2: Home Dog Grinder
avg_reb = merged['REB'].mean()
avg_tov = merged['TOV'].mean()
home_dog_mask = (merged['Is_Home'] == True) & (merged['SPREAD_LINE'] > 0) & (merged['REB'] > avg_reb) & (merged['TOV'] < avg_tov)
home_dog_df = merged[home_dog_mask]
home_dog_precision = home_dog_df['Covered'].mean()
print(f"Home Dog Grinder: {len(home_dog_df)} samples, {home_dog_precision:.2%}")

# Specialist 3: Pace Hunter
avg_fga = merged['FGA'].mean()
pace_hunter_mask = (merged['FGA'] > avg_fga) & (merged['FGA_opp'] > avg_fga) & (merged['SPREAD_LINE'] > 0)
pace_hunter_df = merged[pace_hunter_mask]
pace_hunter_precision = pace_hunter_df['Covered'].mean()
print(f"Pace Hunter: {len(pace_hunter_df)} samples, {pace_hunter_precision:.2%}")

# Log progress
with open('projects/nba_betting/WAR_ROOM_SYSTEM.md', 'a') as f:
    f.write("\n## Specialist Hunt Progress - 2026-02-02\n")
    f.write(f"- B2B Punisher: {b2b_punisher_precision:.2%}\n")
    f.write(f"- Home Dog Grinder: {home_dog_precision:.2%}\n")
    f.write(f"- Pace Hunter: {pace_hunter_precision:.2%}\n")

if b2b_punisher_precision > 0.55:
    with open('projects/nba_betting/b2b_punisher.txt', 'w') as f:
        f.write("B2B Punisher Logic: (Rest > 1) & (Opponent Rest == 1)\n")
        f.write(f"Precision: {b2b_punisher_precision:.2%}\n")
if home_dog_precision > 0.55:
    with open('projects/nba_betting/home_dog_grinder.txt', 'w') as f:
        f.write("Home Dog Grinder Logic: Is_Home & Spread > 0 & REB > Avg & TOV < Avg\n")
        f.write(f"Precision: {home_dog_precision:.2%}\n")
if pace_hunter_precision > 0.55:
    with open('projects/nba_betting/pace_hunter.txt', 'w') as f:
        f.write("Pace Hunter Logic: FGA > Avg & Opponent FGA > Avg & Spread > 0\n")
        f.write(f"Precision: {pace_hunter_precision:.2%}\n")
