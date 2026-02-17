import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import precision_score, accuracy_score
from sklearn.preprocessing import StandardScaler

def run_cascade_v3():
    print("\n--- Starting Loop 3.7: Feature Difference Engine (The Contrast) ---")
    df = pd.read_csv("projects/nba_betting/data/pro_dataset_v1.csv")
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE')
    
    # CORE DIFFERENTIALS ONLY (Reducing noise)
    base_stats = ['PTS', 'FG_PCT', 'FG3_PCT', 'FT_PCT', 'OREB', 'DREB', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'PLUS_MINUS']
    diff_features = []
    for stat in base_stats:
        for period in ['5', '10']:
            col_diff = f'{stat}_DIFF_ROLL{period}'
            df[col_diff] = df[f'{stat}_ROLL{period}_HOME'] - df[f'{stat}_ROLL{period}_AWAY']
            diff_features.append(col_diff)

    # ADD THE SPREAD ERROR PROXY
    # We hypothesize the bookies overvalue certain stats.
    # We will feed the RAW SPREAD alongside the stats.
    all_features = diff_features + ['line'] 
    
    df = df.dropna(subset=all_features + ['PLUS_MINUS_HOME']).copy()
    X = df[all_features]
    y_cover = (df['PLUS_MINUS_HOME'] + df['line'] > 0).astype(int)
    
    n = len(df)
    train_end = int(n * 0.7)
    X_train, y_train = X.iloc[:train_end], y_cover.iloc[:train_end]
    X_val, y_val = X.iloc[train_end:], y_cover.iloc[train_end:]
    
    scaler = StandardScaler()
    X_train_scl = scaler.fit_transform(X_train)
    X_val_scl = scaler.transform(X_val)
    
    print("Training Stage 1 (Ensemble Logit)...")
    m1 = LogisticRegression(C=0.1).fit(X_train_scl, y_train)
    print("Training Stage 2 (Deep XGB)...")
    m2 = xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.01).fit(X_train, y_train)
    
    # Probs
    p1 = m1.predict_proba(X_val_scl)[:, 1]
    p2 = m2.predict_proba(X_val)[:, 1]
    
    final_p = (p1 + p2) / 2
    
    print("\nEvaluating High-Confidence Discrepancies:")
    for thresh in [0.5, 0.55, 0.6, 0.65]:
        mask = (final_p > thresh) | (final_p < (1 - thresh))
        if mask.sum() > 0:
            preds = (final_p[mask] > 0.5).astype(int)
            prec = precision_score(y_val[mask], preds)
            print(f"Confidence {thresh*100:.0f}%: Prec={prec:.4f}, Bets={mask.sum()}/{len(y_val)}")

if __name__ == "__main__":
    run_cascade_v3()
