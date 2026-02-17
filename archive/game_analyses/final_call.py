from services.nba_service import NBAService
import pandas as pd
import joblib

nba = NBAService()
m = joblib.load("projects/nba_betting/models/consensus_committee_v1.pkl")
model_nn, model_xgb = m['model_nn'], m['model_xgb']
scaler, features, calibrator = m['scaler'], m['features'], m['calibrator']

def get_prob(h_id, a_id, h_gap, a_gap):
    h_stats = nba.get_rolling_stats(h_id)
    a_stats = nba.get_rolling_stats(a_id)
    vec = {**{f'h_{k}': v for k, v in h_stats.items()}, **{f'a_{k}': v for k, v in a_stats.items()}}
    vec['h_star_gap'] = h_gap * 0.2
    vec['a_star_gap'] = a_gap * 0.2
    vec['star_gap_diff'] = vec['h_star_gap'] - vec['a_star_gap']
    vec['days_into_season'] = 110
    X_scaled = scaler.transform(pd.DataFrame([vec])[features])
    p_nn = model_nn.predict_proba(X_scaled)[0][1]
    p_xgb = model_xgb.predict_proba(X_scaled)[0][1]
    p_home = calibrator.predict([(p_nn + p_xgb) / 2])[0]
    return p_home

# 1. CHA (Home) vs DET
p_cha = get_prob(1610612766, 1610612765, 3.0, 4.0)
print(f"CHA vs DET Prob: {p_cha:.4f} (Odds 2.15, Implied 0.465)")

# 2. LAL (Home) vs OKC
p_lal = get_prob(1610612747, 1610612760, 3.5, 8.0) # Luka OUT, SGA OUT
print(f"LAL vs OKC Prob: {p_lal:.4f} (Odds OKC 1.59, Implied 0.629)")
