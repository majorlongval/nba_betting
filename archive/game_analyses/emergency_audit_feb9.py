import sys
sys.path.insert(0, '/home/jordan/.openclaw/workspace')

from services.nba_service import NBAService
import pandas as pd
import joblib

nba = NBAService()
m = joblib.load('models/consensus_committee_v1.pkl')
model_nn, model_xgb = m['model_nn'], m['model_xgb']
scaler, features, calibrator = m['scaler'], m['features'], m['calibrator']

# Fetch tonight's slate
slate = nba.get_slate("2026-02-09")

print("=== 🚨 EMERGENCY AUDIT: Feb 9 Predictions ===\n")

# Miami vs Utah
mia_uta = slate[(slate['HOME_TEAM_ID'] == 1610612748) & (slate['VISITOR_TEAM_ID'] == 1610612762)]
if not mia_uta.empty:
    print("GAME: UTA @ MIA")
    print("ACTUAL RESULT: UTA 115, MIA 111 (UTA Won)")
    
    h_id, a_id = 1610612748, 1610612762
    row_h = {f'h_{k}': v for k, v in nba.get_rolling_stats(h_id).items()}
    row_a = {f'a_{k}': v for k, v in nba.get_rolling_stats(a_id).items()}
    
    vec = {**row_h, **row_a}
    vec['h_star_gap'] = 0.0
    vec['a_star_gap'] = 0.0
    vec['star_gap_diff'] = 0.0
    vec['days_into_season'] = 110
    
    X_scaled = scaler.transform(pd.DataFrame([vec])[features])
    
    p_nn = model_nn.predict_proba(X_scaled)[0][1]
    p_xgb = model_xgb.predict_proba(X_scaled)[0][1]
    raw_avg = (p_nn + p_xgb) / 2
    p_home = calibrator.predict([raw_avg])[0]
    
    print(f"MODEL P(MIA Win): {p_home:.1%}")
    print(f"MODEL P(UTA Win): {1-p_home:.1%}")
    print(f"MODEL PICK: {'MIA' if p_home > 0.5 else 'UTA'}")
    print(f"WE BET: MIA")
    print(f"RESULT: ❌ WRONG\n")

# Charlotte vs Detroit  
cha_det = slate[(slate['HOME_TEAM_ID'] == 1610612766) & (slate['VISITOR_TEAM_ID'] == 1610612765)]
if not cha_det.empty:
    print("GAME: DET @ CHA")
    print("ACTUAL RESULT: DET 110, CHA 104 (DET Won)")
    
    h_id, a_id = 1610612766, 1610612765
    row_h = {f'h_{k}': v for k, v in nba.get_rolling_stats(h_id).items()}
    row_a = {f'a_{k}': v for k, v in nba.get_rolling_stats(a_id).items()}
    
    vec = {**row_h, **row_a}
    vec['h_star_gap'] = 0.0
    vec['a_star_gap'] = 0.0
    vec['star_gap_diff'] = 0.0
    vec['days_into_season'] = 110
    
    X_scaled = scaler.transform(pd.DataFrame([vec])[features])
    
    p_nn = model_nn.predict_proba(X_scaled)[0][1]
    p_xgb = model_xgb.predict_proba(X_scaled)[0][1]
    raw_avg = (p_nn + p_xgb) / 2
    p_home = calibrator.predict([raw_avg])[0]
    
    print(f"MODEL P(CHA Win): {p_home:.1%}")
    print(f"MODEL P(DET Win): {1-p_home:.1%}")
    print(f"MODEL PICK: {'CHA' if p_home > 0.5 else 'DET'}")
    print(f"WE BET: CHA")
    print(f"RESULT: ❌ WRONG")
