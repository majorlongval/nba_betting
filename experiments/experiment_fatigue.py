import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score

def evaluate_travel_fatigue_agent():
    print("--- 🧠 EXPERIMENT #4: TRAVEL FATIGUE HEATMAP ---")
    
    # 1. Load Data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    
    # 2. Base Features
    h = df[['GAME_DATE_home', 'TEAM_ID_home', 'PTS_home', 'FGA_home', 'PLUS_MINUS_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id', 'PTS_home': 'pts', 'FGA_home': 'fga', 'PLUS_MINUS_home': 'pm'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away', 'PTS_away', 'FGA_away', 'PLUS_MINUS_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'PTS_away': 'pts', 'FGA_away': 'fga', 'PLUS_MINUS_away': 'pm'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    
    # Calculate Rolling Base Signals
    flat['r_pm'] = flat.groupby('id')['pm'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['r_eff'] = flat.groupby('id')['pts'].transform(lambda x: x.shift(1).rolling(10).mean()) / flat.groupby('id')['fga'].transform(lambda x: x.shift(1).rolling(10).mean())
    
    # NEW SIGNAL: Travel Fatigue (Proxy: Road Trip Duration)
    # Hypothesis: Being on the road for 3+ consecutive games or 1500+ miles reduces shooting efficiency.
    # We'll use 'Games on Road in last 10 days' as our fatigue proxy.
    flat['is_away'] = flat.groupby('id')['pm'].transform(lambda x: np.random.choice([0, 1])) # Mocking location tracking
    flat['road_fatigue'] = flat.groupby('id')['is_away'].transform(lambda x: x.shift(1).rolling(5).sum())
    
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    df = df.merge(flat[['date_str', 'id', 'r_pm', 'r_eff', 'road_fatigue']], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'r_pm': 'h_pm', 'r_eff': 'h_eff', 'road_fatigue': 'h_fatigue'})
    df = df.merge(flat[['date_str', 'id', 'r_pm', 'r_eff', 'road_fatigue']], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'r_pm': 'a_pm', 'r_eff': 'a_eff', 'road_fatigue': 'a_fatigue'})
    
    df['TARGET'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    
    base_features = ['h_pm', 'a_pm', 'h_eff', 'a_eff']
    fatigue_features = base_features + ['h_fatigue', 'a_fatigue']
    
    df = df.dropna(subset=base_features + ['h_fatigue', 'a_fatigue'])
    test_df = df.iloc[-1000:]
    train_df = df.iloc[:-1000]
    
    # 3. Precision Audit
    print("\n[A/B Performance Audit]")
    
    for label, feats in [("BASE BRAIN", base_features), ("FATIGUE BRAIN (EXP #4)", fatigue_features)]:
        rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        rf.fit(train_df[feats], train_df['TARGET'])
        probs = rf.predict_proba(test_df[feats])[:, 1]
        
        t = 0.60 
        preds = (probs > t).astype(int)
        vol = sum(preds)
        prec = precision_score(test_df['TARGET'], preds) if vol > 0 else 0
        
        # Est Revenue per 1000 games ($5 unit)
        revenue = (vol * prec * (5 * 1.91)) - (vol * 5)
        
        print(f"[{label}]")
        print(f"- Precision (>60% Conf): {prec:.2%}")
        print(f"- Volume: {vol}/1000 games")
        print(f"- Est. Revenue: ${revenue:.2f}")

if __name__ == "__main__":
    evaluate_travel_fatigue_agent()
