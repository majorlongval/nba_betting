import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score

def analyze_precision_contribution():
    print("--- 🧠 MASTER BRAIN: PRECISION CONTRIBUTION AUDIT ---")
    
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    h = df[['GAME_DATE_home', 'TEAM_ID_home', 'PTS_home', 'FGA_home', 'REB_home', 'TOV_home', 'FT_PCT_home', 'PLUS_MINUS_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id', 'PTS_home': 'pts', 'FGA_home': 'fga', 'REB_home': 'reb', 'TOV_home': 'tov', 'FT_PCT_home': 'ft', 'PLUS_MINUS_home': 'pm'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away', 'PTS_away', 'FGA_away', 'REB_away', 'TOV_away', 'FT_PCT_away', 'PLUS_MINUS_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'PTS_away': 'pts', 'FGA_away': 'fga', 'REB_away': 'reb', 'TOV_away': 'tov', 'FT_PCT_away': 'ft', 'PLUS_MINUS_away': 'pm'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    
    # Pre-Tipoff Signals
    flat['r_pm'] = flat.groupby('id')['pm'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['r_eff'] = flat.groupby('id')['pts'].transform(lambda x: x.shift(1).rolling(10).mean()) / flat.groupby('id')['fga'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['r_reb'] = flat.groupby('id')['reb'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['r_tov'] = flat.groupby('id')['tov'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['r_ft'] = flat.groupby('id')['ft'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['is_b2b'] = (flat.groupby('id')['date'].diff().dt.days == 1).astype(int)
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    
    df = df.merge(flat[['date_str', 'id', 'r_pm', 'r_eff', 'r_reb', 'r_tov', 'r_ft', 'is_b2b']], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'r_pm': 'h_pm', 'r_eff': 'h_eff', 'r_reb': 'h_reb', 'r_tov': 'h_tov', 'r_ft': 'h_ft', 'is_b2b': 'h_b2b'})
    df = df.merge(flat[['date_str', 'id', 'r_pm', 'r_eff', 'r_reb', 'r_tov', 'r_ft', 'is_b2b']], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'r_pm': 'a_pm', 'r_eff': 'a_eff', 'r_reb': 'a_reb', 'r_tov': 'a_tov', 'r_ft': 'a_ft', 'is_b2b': 'a_b2b'})
    df['TARGET'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    
    # Evaluate every agent individually vs the target
    agents = [
        {"name": "Rest Specialist", "feats": ['h_b2b', 'a_b2b']},
        {"name": "Efficiency Engine", "feats": ['h_eff', 'a_eff']},
        {"name": "Glass Dominator", "feats": ['h_reb', 'a_reb']},
        {"name": "Security Scout", "feats": ['h_tov', 'a_tov']},
        {"name": "Closer Logic", "feats": ['h_ft', 'a_ft']}
    ]
    
    print(f"{'AGENT NAME':<20} | {'INDIVIDUAL PRECISION':<20}")
    print("-" * 45)
    
    for agent in agents:
        clean_df = df.dropna(subset=agent['feats'])
        train_df = clean_df.iloc[:-1000]
        test_df = clean_df.iloc[-1000:]
        
        rf = RandomForestClassifier(n_estimators=500, max_depth=4, random_state=42)
        rf.fit(train_df[agent['feats']], train_df['TARGET'])
        probs = rf.predict_proba(test_df[agent['feats']])[:, 1]
        
        # Test top 20% of their individual picks
        thresh = np.percentile(probs, 80)
        preds = (probs > thresh).astype(int)
        prec = precision_score(test_df['TARGET'], preds)
        print(f"{agent['name']:<20} | {prec:>19.2%}")

if __name__ == "__main__":
    analyze_precision_contribution()
