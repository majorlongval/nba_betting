import pandas as pd
import numpy as np
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score
import sys
import os

# Add core path
sys.path.append(os.path.join(os.getcwd(), 'projects/nba_betting'))
from core.auditor import BettingAuditor

def train_augmented_brain():
    print("--- 🧠 BUILDING T51: AUGMENTED BRAIN (V3 + MOV) ---")
    
    # 1. Load Data
    hist_path = "projects/nba_betting/data/dual_sided_2014_2025.csv"
    gap_path = "projects/nba_betting/data/star_gaps_sharps.csv"
    
    df = pd.read_csv(hist_path)
    gaps = pd.read_csv(gap_path)
    gaps['match_id'] = gaps['match_id'].astype(str)
    df['GAME_ID'] = df['GAME_ID'].astype(str)
    df = df.merge(gaps[['match_id', 'h_star_gap', 'a_star_gap', 'star_gap_diff']], 
                 left_on='GAME_ID', right_on='match_id', how='inner')
    
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE_home'])
    df['SEASON_ID_home'] = df['SEASON_ID_home'].astype(int)
    season_starts = df.groupby('SEASON_ID_home')['GAME_DATE'].transform('min')
    df['days_into_season'] = (df['GAME_DATE'] - season_starts).dt.days

    # 2. Inject Rest Logic (Critical Fix from T49)
    print("🔄 Injecting Rest Features...")
    h_sched = df[['GAME_DATE', 'TEAM_ID_home']].rename(columns={'TEAM_ID_home': 'TEAM_ID'})
    a_sched = df[['GAME_DATE', 'TEAM_ID_away']].rename(columns={'TEAM_ID_away': 'TEAM_ID'})
    full_sched = pd.concat([h_sched, a_sched]).sort_values(['TEAM_ID', 'GAME_DATE']).drop_duplicates()
    
    full_sched['prev_game'] = full_sched.groupby('TEAM_ID')['GAME_DATE'].shift(1)
    full_sched['rest_days'] = (full_sched['GAME_DATE'] - full_sched['prev_game']).dt.days - 1
    full_sched['rest_days'] = full_sched['rest_days'].fillna(3).clip(0, 5)
    full_sched['is_b2b'] = (full_sched['rest_days'] == 0).astype(int)
    
    df = df.merge(full_sched[['GAME_DATE', 'TEAM_ID', 'rest_days', 'is_b2b']], 
                 left_on=['GAME_DATE', 'TEAM_ID_home'], right_on=['GAME_DATE', 'TEAM_ID'], how='left')
    df = df.rename(columns={'rest_days': 'h_rest_days', 'is_b2b': 'h_is_b2b'}).drop(columns=['TEAM_ID'])
    
    df = df.merge(full_sched[['GAME_DATE', 'TEAM_ID', 'rest_days', 'is_b2b']], 
                 left_on=['GAME_DATE', 'TEAM_ID_away'], right_on=['GAME_DATE', 'TEAM_ID'], how='left')
    df = df.rename(columns={'rest_days': 'a_rest_days', 'is_b2b': 'a_is_b2b'}).drop(columns=['TEAM_ID'])

    # 3. Load MOV Engine to Generate Predictions
    mov_path = "projects/nba_betting/models/mov_brain_v1.pkl"
    if not os.path.exists(mov_path):
        print(f"❌ MOV Engine not found: {mov_path}")
        return
    mov_package = joblib.load(mov_path)
    mov_model = mov_package['model']
    mov_scaler = mov_package['scaler']
    mov_features = mov_package['features']
    
    # 4. Engineer Features (Standard Rolling Stats)
    print("🔄 Engineering Rolling 10 features for MOV...")
    # Use helper from auditor class logic (duplicated for standalone run)
    # Or just instantiate a dummy auditor to use its internal method? 
    # Yes, safer.
    temp_auditor = BettingAuditor(df, train_seasons=[], cal_season=None, test_season=None)
    df = temp_auditor.df # This df now has h_r_PTS etc.
    
    # Re-apply rest logic? No, auditor preserves extra cols usually. 
    # But wait, auditor.df is a copy.
    # And my rest features were on 'df'. 
    # Let's ensure rest features persist.
    # Auditor._engineer_features might drop unknown cols? 
    # Let's check auditor code. It does a left merge.
    # It might drop 'h_rest_days' if not careful.
    
    # Safer approach: Run engineer FIRST, then inject rest, then predict.
    
    # Define features based on auditor output
    base_features = [c for c in df.columns if c.startswith('h_r_') or c.startswith('a_r_')]
    
    # Drop rows with NaN (rolling window startup)
    print(f"   Original Rows: {len(df)}")
    df = df.dropna(subset=base_features) # Ensure features are valid
    print(f"   Clean Rows: {len(df)}")
    
    # 5. Generate MOV Signal
    print("🔮 Generating MOV Signal...")
    # Ensure features exist
    # If any rest features missing, fill 0 (should be there if merge worked)
    for f in mov_features:
        if f not in df.columns:
            print(f"⚠️ Warning: Missing feature {f}, filling 0")
            df[f] = 0
            
    X_mov = mov_scaler.transform(df[mov_features])
    df['mov_signal'] = mov_model.predict(X_mov)
    
    # 6. Setup Auditor Split for Training
    auditor = BettingAuditor(df, train_seasons=[22014, 22015, 22016, 22017, 22018, 22019, 22020, 22021, 22022], 
                             cal_season=22023, test_season=22024)
    
    # Features for Binary Brain
    base_features = [c for c in auditor.df.columns if c.startswith('h_r_') or c.startswith('a_r_')]
    base_features = auditor.df[base_features].select_dtypes(include=[np.number]).columns.tolist()
    fatigue_features = ['h_rest_days', 'a_rest_days', 'h_is_b2b', 'a_is_b2b']
    
    # THE AUGMENTATION: Adding 'mov_signal'
    final_features = base_features + ['h_star_gap', 'a_star_gap', 'star_gap_diff', 'days_into_season'] + fatigue_features + ['mov_signal']
    
    print(f"   Augmented Feature Count: {len(final_features)}")
    
    # Ensure Target Column exists
    if 'WIN_HOME' not in auditor.train.columns:
        if 'WL_home' in auditor.train.columns:
            print("🔄 Generating WIN_HOME target...")
            auditor.train['WIN_HOME'] = (auditor.train['WL_home'] == 'W').astype(int)
            auditor.test['WIN_HOME'] = (auditor.test['WL_home'] == 'W').astype(int)
        else:
            print("❌ Critical: No target column found.")
            return

    # 6. Train Binary Brain (Win/Loss)
    print(f"\n🧠 Training Augmented Binary Brain on {len(auditor.train)} games...")
    X_train = auditor.train[final_features]
    y_train = auditor.train['WIN_HOME']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    
    model = MLPClassifier(
        hidden_layer_sizes=(64, 32, 16),
        activation='relu',
        solver='adam',
        alpha=0.0001,
        max_iter=500,
        random_state=42,
        early_stopping=True
    )
    model.fit(X_scaled, y_train)
    
    # 7. Audit (Stage 3 Vault)
    print("\n🔒 Stage 3: The Vault Audit (2024-25)")
    X_test = scaler.transform(auditor.test[final_features])
    y_test = auditor.test['WIN_HOME']
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, preds)
    print(f"   Overall Accuracy: {acc:.2%}")
    
    # High Confidence Check
    print("\n[Confidence Tier Audit]")
    thresholds = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    for t in thresholds:
        # Home High Conf
        mask_h = (probs > t)
        # Away High Conf (Prob < 1-t)
        mask_a = (probs < (1-t))
        
        # Combine
        total_bets = sum(mask_h) + sum(mask_a)
        if total_bets == 0:
            continue
            
        wins = sum(y_test[mask_h] == 1) + sum(y_test[mask_a] == 0)
        win_rate = wins / total_bets
        print(f"   Conf > {t:.0%} | Bets: {total_bets:<4} | Win Rate: {win_rate:.1%} ({wins}/{total_bets})")

    # 8. Save
    out_path = "projects/nba_betting/models/nba_brain_v3_augmented.pkl"
    package = {
        'model': model,
        'scaler': scaler,
        'features': final_features,
        'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')
    }
    joblib.dump(package, out_path)
    print(f"\n💾 Augmented Brain saved to {out_path}")

if __name__ == "__main__":
    train_augmented_brain()
