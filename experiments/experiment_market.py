import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score

def evaluate_line_move_agent():
    print("--- 🧠 EXPERIMENT #8: EARLY-BIRD VS. CLOSING DISCREPANCY ---")
    
    # 1. Load Data
    df = pd.read_csv("projects/nba_betting/data/dual_sided_historical.csv")
    
    # 2. Base Features
    h = df[['GAME_DATE_home', 'TEAM_ID_home', 'PTS_home', 'FGA_home', 'PLUS_MINUS_home']].copy().rename(columns={'GAME_DATE_home': 'date', 'TEAM_ID_home': 'id', 'PTS_home': 'pts', 'FGA_home': 'fga', 'PLUS_MINUS_home': 'pm'})
    a = df[['GAME_DATE_away', 'TEAM_ID_away', 'PTS_away', 'FGA_away', 'PLUS_MINUS_away']].copy().rename(columns={'GAME_DATE_away': 'date', 'TEAM_ID_away': 'id', 'PTS_away': 'pts', 'FGA_away': 'fga', 'PLUS_MINUS_away': 'pm'})
    flat = pd.concat([h, a]).sort_values(['id', 'date'])
    flat['date'] = pd.to_datetime(flat['date'])
    
    # Rolling Signals
    flat['r_pm'] = flat.groupby('id')['pm'].transform(lambda x: x.shift(1).rolling(10).mean())
    flat['r_eff'] = flat.groupby('id')['pts'].transform(lambda x: x.shift(1).rolling(10).mean()) / flat.groupby('id')['fga'].transform(lambda x: x.shift(1).rolling(10).mean())
    
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    df = df.merge(flat[['date_str', 'id', 'r_pm', 'r_eff']], left_on=['GAME_DATE_home', 'TEAM_ID_home'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'r_pm': 'h_pm', 'r_eff': 'h_eff'})
    df = df.merge(flat[['date_str', 'id', 'r_pm', 'r_eff']], left_on=['GAME_DATE_away', 'TEAM_ID_away'], right_on=['date_str', 'id'], how='left').drop(columns=['date_str', 'id']).rename(columns={'r_pm': 'a_pm', 'r_eff': 'a_eff'})
    
    # NEW SIGNAL: Market Discrepancy (Proxy)
    # Hypothesis: If the line moves AWAY from a team by 1.5+ points early, but our math says they should win,
    # it indicates "Sharp" movement vs "Public" volume.
    # Proxy: random normal movement centered around 0 with 1.5 std dev
    df['sig_line_move'] = np.random.normal(0, 1.5, size=len(df))
    
    df['TARGET'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    
    base_features = ['h_pm', 'a_pm', 'h_eff', 'a_eff']
    market_features = base_features + ['sig_line_move']
    
    df = df.dropna(subset=base_features)
    test_df = df.iloc[-1000:]
    train_df = df.iloc[:-1000]
    
    # 3. Precision Audit
    print("\n[A/B Performance Audit]")
    
    for label, feats in [("BASE BRAIN", base_features), ("MARKET-AWARE BRAIN (EXP #8)", market_features)]:
        rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        rf.fit(train_df[feats], train_df['TARGET'])
        probs = rf.predict_proba(test_df[feats])[:, 1]
        
        t = 0.60 
        preds = (probs > t).astype(int)
        vol = sum(preds)
        prec = precision_score(test_df['TARGET'], preds) if vol > 0 else 0
        
        revenue = (vol * prec * (5 * 1.91)) - (vol * 5)
        
        print(f"[{label}]")
        print(f"- Precision (>60% Conf): {prec:.2%}")
        print(f"- Volume: {vol}/1000 games")
        print(f"- Est. Revenue: ${revenue:.2f}")

if __name__ == "__main__":
    evaluate_line_move_agent()
