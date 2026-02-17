import pandas as pd
import numpy as np
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import log_loss, accuracy_score
import os

def run_3p_moneyline_experiment():
    print("\n--- 💰 EXPERIMENT: 3PAR ON MONEYLINE ENGINE ---")
    
    # 1. Load Data
    data_path = "projects/nba_betting/data/dual_sided_historical.csv"
    df = pd.read_csv(data_path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE_home'])
    
    # 2. Build Rolling Features (Lagged by 1 game)
    h_cols = [c for c in df.columns if '_home' in c and c not in ['SEASON_ID_home', 'TEAM_ID_home', 'GAME_DATE_home', 'MATCHUP_home', 'WL_home', 'VIDEO_AVAILABLE_home', 'Is_Home_home']]
    a_cols = [c for c in df.columns if '_away' in c and c not in ['SEASON_ID_away', 'TEAM_ID_away', 'GAME_DATE_away', 'MATCHUP_away', 'WL_away', 'VIDEO_AVAILABLE_away', 'Is_Home_away']]
    
    h_df = df[['GAME_DATE', 'TEAM_ID_home'] + h_cols].rename(columns={c: c.replace('_home', '') for c in h_cols + ['TEAM_ID_home']})
    a_df = df[['GAME_DATE', 'TEAM_ID_away'] + a_cols].rename(columns={c: c.replace('_away', '') for c in a_cols + ['TEAM_ID_away']})
    flat = pd.concat([h_df, a_df]).sort_values(['TEAM_ID', 'GAME_DATE'])
    flat['date'] = pd.to_datetime(flat['GAME_DATE'])
    
    # 3PAR specific
    flat['3par'] = flat['FG3A'] / flat['FGA'].replace(0, np.nan)
    
    stat_cols = [c for c in flat.select_dtypes(include=[np.number]).columns if c not in ['GAME_DATE', 'TEAM_ID', 'date']]
    for col in stat_cols + ['3par']:
        flat[f'r_{col}'] = flat.groupby('TEAM_ID')[col].transform(lambda x: x.shift(1).rolling(10).mean())
    
    flat['date_str'] = flat['date'].dt.strftime('%Y-%m-%d')
    df['date_str'] = df['GAME_DATE'].dt.strftime('%Y-%m-%d')
    
    r_cols = [f'r_{c}' for c in stat_cols]
    df = df.merge(flat[['date_str', 'TEAM_ID'] + r_cols + ['r_3par']], left_on=['date_str', 'TEAM_ID_home'], right_on=['date_str', 'TEAM_ID'], how='left').rename(columns={c: f'h_{c}' for c in r_cols + ['r_3par']}).drop(columns=['TEAM_ID'])
    df = df.merge(flat[['date_str', 'TEAM_ID'] + r_cols + ['r_3par']], left_on=['date_str', 'TEAM_ID_away'], right_on=['date_str', 'TEAM_ID'], how='left').rename(columns={c: f'a_{c}' for c in r_cols + ['r_3par']}).drop(columns=['TEAM_ID'])
    
    # Features
    base_features = [c for c in df.columns if (c.startswith('h_r_') or c.startswith('a_r_')) and '3par' not in c]
    new_features = base_features + ['h_r_3par', 'a_r_3par']
    
    df['WIN_HOME'] = (df['PLUS_MINUS_home'] > 0).astype(int)
    
    # 4. Splits
    train_df = df[df['SEASON_ID_home'].isin([22021, 22022])].dropna(subset=new_features + ['WIN_HOME'])
    cal_df = df[df['SEASON_ID_home'] == 22024].dropna(subset=new_features + ['WIN_HOME'])
    
    # 5. Train & Compare
    def train_and_eval(f_list, name):
        scaler = RobustScaler()
        X_train = scaler.fit_transform(train_df[f_list])
        model = MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=1000, random_state=42, early_stopping=True)
        model.fit(X_train, train_df['WIN_HOME'])
        
        X_cal = scaler.transform(cal_df[f_list])
        probs = model.predict_proba(X_cal)[:, 1]
        acc = accuracy_score(cal_df['WIN_HOME'], (probs > 0.5))
        ll = log_loss(cal_df['WIN_HOME'], probs)
        print(f"[{name}] Acc: {acc:.2%} | LogLoss: {ll:.4f}")
        return acc, ll

    train_and_eval(base_features, "Baseline ML")
    train_and_eval(new_features, "3PAR-Enhanced ML")

if __name__ == "__main__":
    run_3p_moneyline_experiment()
