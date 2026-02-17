import datetime
import os
import joblib
import pandas as pd
from services.nba_service import NBAService
try:
    from integrity_guardrail import check_integrity
except ImportError:
    from projects.nba_betting.integrity_guardrail import check_integrity

def get_tomorrow_slate():
    nba = NBAService()
    tomorrow = (datetime.datetime.now() + datetime.timedelta(days=1)).strftime('%Y-%m-%d')
    print(f"📅 Fetching slate for tomorrow: {tomorrow}")
    
    slate = nba.get_slate(tomorrow)
    if slate.empty:
        print(f"No games found for {tomorrow}.")
        return

    # Load Models
    model_path = "projects/nba_betting/models/deep_memory_v3_ENSEMBLE.pkl"
    m = joblib.load(model_path)
    model_nn, model_xgb = m['model_nn'], m['model_xgb']
    scaler, features = m['scaler'], m['features']
    
    mov_path = "projects/nba_betting/models/mov_brain_v1.pkl"
    mov_m = joblib.load(mov_path)
    mov_model, mov_scaler, mov_features, mov_sigma = mov_m['model'], mov_m['scaler'], mov_m['features'], mov_m['sigma']

    print(f"{'GAME':<12} {'PROB':<6} {'MOV':<6} {'FLAGS'}")
    print("-" * 40)

    for idx, game in slate.iterrows():
        home_id = game['HOME_TEAM_ID']
        away_id = game['VISITOR_TEAM_ID']
        home_abbr = nba.team_abbr_map.get(home_id, "UNK")
        away_abbr = nba.team_abbr_map.get(away_id, "UNK")
        
        # Build vector
        vec_dict = nba.build_matchup_vector(home_id, away_id, tomorrow, 100) # days_into_season is placeholder
        
        # Add missing rest_days placeholders
        vec_dict['h_rest_days'] = 1.0
        vec_dict['a_rest_days'] = 1.0
        
        vec_df = pd.DataFrame([vec_dict])
        
        # Binary Prob (Ensemble)
        X_scaled = scaler.transform(vec_df[features])
        p_nn = model_nn.predict_proba(X_scaled)[0][1]
        p_xgb = model_xgb.predict_proba(vec_df[features])[0][1]
        prob = (p_nn + p_xgb) / 2
        
        # MOV
        X_mov = mov_scaler.transform(vec_df[mov_features])
        mov = mov_model.predict(X_mov)[0]
        
        # Flags
        h_trap = nba.get_trap_status(home_id)
        a_trap = nba.get_trap_status(away_id)
        trap_flag = "🪤" if (h_trap or a_trap) else ""
        
        # Integrity check
        stable, reason = check_integrity(
            home_abbr, away_abbr, 
            vec_dict['h_star_gap'], vec_dict['a_star_gap'], 
            prob, 
            vec_dict['h_r_PTS'] / 110, # Proxy for win pct for now
            vec_dict['a_r_PTS'] / 110
        )
        warn_flag = "⚠️" if not stable else ""
        
        print(f"{away_abbr}@{home_abbr:<8} {prob:.1%} {mov:+.1f} {trap_flag}{warn_flag}")

if __name__ == "__main__":
    get_tomorrow_slate()
