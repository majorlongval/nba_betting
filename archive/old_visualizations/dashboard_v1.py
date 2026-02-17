from services.nba_service import NBAService
import pandas as pd
import numpy as np
import joblib
import datetime
import os
import warnings
import sys
from scipy.stats import norm
try:
    from integrity_guardrail import check_integrity
except ImportError:
    from projects.nba_betting.integrity_guardrail import check_integrity

warnings.filterwarnings('ignore')

import time

def get_dashboard():
    # sys.stdout.flush()
    # 1. Setup
    nba = NBAService()
    
    # Model A: Binary Consensus (Deep Memory V3)
    model_path = "projects/nba_betting/models/deep_memory_v3_ENSEMBLE.pkl"
    if not os.path.exists(model_path):
        # Fallback to committee name
        model_path = "projects/nba_betting/models/consensus_committee_v1.pkl"
        
    if not os.path.exists(model_path):
        return "❌ Error: Production model not found."
    m = joblib.load(model_path)
    model_nn, model_xgb = m['model_nn'], m['model_xgb']
    scaler, features = m['scaler'], m['features']
    platt_nn, platt_xgb = m.get('platt_nn'), m.get('platt_xgb')
    # Backward compatibility for calibrator key
    calibrator = m.get('calibrator')
    
    # Model B: MOV Engine (Brain V4)
    mov_path = "projects/nba_betting/models/mov_brain_v1.pkl"
    if os.path.exists(mov_path):
        mov_m = joblib.load(mov_path)
        mov_model, mov_scaler, mov_features, mov_sigma = mov_m['model'], mov_m['scaler'], mov_m['features'], mov_m['sigma']
    else:
        mov_model = None

    # 2. Fetch Slate
    import sys
    if "--tomorrow" in sys.argv:
        target_date = (datetime.datetime.now() + datetime.timedelta(days=1)).strftime('%Y-%m-%d')
    else:
        target_date = datetime.datetime.now().strftime('%Y-%m-%d')

    print(f"DEBUG: Target Date is {target_date}")
    # sys.stdout.flush()
    slate = nba.get_slate(target_date)
    print(f"DEBUG: Found {len(slate)} games")
    if slate.empty:
        return f"📅 No games scheduled for {target_date}."

    # 3. Fetch Context
    days_into = 111 
    results = []
    
    print(f"DEBUG: Processing {len(slate)} games...")
    sys.stdout.flush()
    
    # Dynamic Bankroll from Log
    bankroll = 50.00 # Default
    log_path = "projects/nba_betting/data/betting_log.csv"
    if os.path.exists(log_path):
        try:
            log_df = pd.read_csv(log_path)
            # Use a manual 'Balance' column or calculate from starting $100
            bankroll = 100.00 + log_df['Profit_Loss'].sum()
        except:
            pass
            
    kelly_multiplier = 0.25
    
    # Current Market Odds (Placeholder for Feb 10 - Should be updated manually or via scraper)
    MARKET_ODDS = {
        # Format: 'AWAY@HOME': {'AWAY': 2.0, 'HOME': 1.8}
    }

    # Load Injuries for Gaps
    gap_df = nba.get_injury_gaps()
    LIVE_GAPS = dict(zip(gap_df.team, gap_df.gap)) if not gap_df.empty else {}

    for _, game in slate.iterrows():
        h_id, a_id = game['HOME_TEAM_ID'], game['VISITOR_TEAM_ID']
        h_name = nba.team_abbr_map.get(h_id, str(h_id))
        a_name = nba.team_abbr_map.get(a_id, str(a_id))
        matchup_key = f"{a_name}@{h_name}"
        
        print(f"DEBUG: Starting matchup {matchup_key}...")
        sys.stdout.flush()
        try:
            # Map injury gaps
            h_gap = 0.0
            a_gap = 0.0
            for code, gap in LIVE_GAPS.items():
                if h_name.startswith(code): h_gap = gap
                if a_name.startswith(code): a_gap = gap

            # Stats fetch
            print(f"DEBUG: Fetching stats for {a_name}@{h_name}...")
            row_h = {f'h_{k}': v for k, v in nba.get_rolling_stats(h_id).items()}
            # time.sleep(0.5) 
            row_a = {f'a_{k}': v for k, v in nba.get_rolling_stats(a_id).items()}
            # time.sleep(0.5)
            
            vec = {**row_h, **row_a}
            vec['h_star_gap'] = h_gap * 0.2
            vec['a_star_gap'] = a_gap * 0.2
            vec['star_gap_diff'] = vec['h_star_gap'] - vec['a_star_gap']
            vec['days_into_season'] = days_into
            
            # Add B2B and Rest Check (New Feature for V3/V4)
            vec['h_is_b2b'] = nba.get_b2b_status(h_id, target_date)
            vec['a_is_b2b'] = nba.get_b2b_status(a_id, target_date)
            vec['h_rest_days'] = nba.get_rest_days(h_id, target_date)
            vec['a_rest_days'] = nba.get_rest_days(a_id, target_date)
            
            # Add Trap Check
            h_trap = nba.get_trap_status(h_id)
            a_trap = nba.get_trap_status(a_id)
            
            # Prediction A: Binary Consensus (Deep Memory V3)
            X_scaled = scaler.transform(pd.DataFrame([vec])[features])
            p_nn = model_nn.predict_proba(X_scaled)[0][1]
            p_xgb = model_xgb.predict_proba(X_scaled)[0][1]
            
            # Calibration logic
            if platt_nn and platt_xgb:
                p_nn_cal = platt_nn.predict_proba([[p_nn]])[0][1]
                p_xgb_cal = platt_xgb.predict_proba([[p_xgb]])[0][1]
                p_home_ens = (p_nn_cal + p_xgb_cal) / 2
            elif calibrator:
                raw_avg = (p_nn + p_xgb) / 2
                if hasattr(calibrator, 'predict_proba'):
                     p_home_ens = calibrator.predict_proba([[raw_avg]])[0][1]
                else:
                     p_home_ens = calibrator.predict([[raw_avg]])[0]
            else:
                p_home_ens = (p_nn + p_xgb) / 2
            
            # --- PREDICTION B: MOV ENGINE ---
            p_home_mov = p_home_ens # Fallback
            pred_mov = 0
            if mov_model:
                X_mov = mov_scaler.transform(pd.DataFrame([vec])[mov_features])
                pred_mov = mov_model.predict(X_mov)[0]
                # P(Home Win) = P(Margin > 0)
                p_home_mov = 1 - norm.cdf(0, loc=pred_mov, scale=mov_sigma)

            # FINAL PROB (Weighted Ensemble or Selection)
            # We'll use MOV for the heavy lifting and cross-reference with Consensus
            p_home = (p_home_ens * 0.4) + (p_home_mov * 0.6)
            
            # NO-DATA GHOST CHECK
            if row_h.get('h_r_PTS', 0) == 0 or row_a.get('a_r_PTS', 0) == 0:
                p_home = 0.5
                p_home_ens = 0.5
                p_home_mov = 0.5
                pred_mov = 0

            # Pick
            if p_home > 0.5:
                pick = h_name
                prob = p_home
            else:
                pick = a_name
                prob = 1 - p_home
            
            is_consensus = (p_nn > 0.5 and p_xgb > 0.5) or (p_nn < 0.5 and p_xgb < 0.5)
            
            # --- INTEGRITY GUARDRAIL ---
            h_win_pct = row_h.get('h_W_PCT_rolling_10', 0.5)
            a_win_pct = row_a.get('a_W_PCT_rolling_10', 0.5)
            # Use proxy if rolling win pct is missing
            if h_win_pct == 0.5 and row_h.get('h_r_PTS', 0) > 0:
                h_win_pct = 0.5 # Default to neutral if not in stats
            
            is_stable, integrity_reason = check_integrity(h_name, a_name, h_gap, a_gap, p_home, h_win_pct, a_win_pct)
            
            print(f"DEBUG: Calculated {matchup_key} -> Pick: {pick}, Prob: {prob:.1%}")
            sys.stdout.flush()
            # ---------------------------

            # Market Math
            game_odds = MARKET_ODDS.get(matchup_key, {})
            odds = game_odds.get(pick, 1.91)
            
            b = odds - 1
            p = prob
            kelly_f = (p * b - (1 - p)) / b if b > 0 else 0
            
            # Force Stake to 0 if Integrity Check fails
            if not is_stable:
                stake = 0
            else:
                stake = bankroll * max(0, kelly_f) * kelly_multiplier
            
            ev_pct = (p * odds) - 1
            ev_dollars = stake * ev_pct if stake > 0 else 0
            
            results.append({
                'matchup': matchup_key,
                'side': pick,
                'prob': prob,
                'odds': odds,
                'ens_prob': p_home_ens if pick == h_name else 1-p_home_ens,
                'mov_prob': p_home_mov if pick == h_name else 1-p_home_mov,
                'pred_mov': pred_mov if pick == h_name else -pred_mov,
                'is_consensus': is_consensus,
                'is_stable': is_stable,
                'integrity_reason': integrity_reason,
                'stake': stake,
                'ev_pct': ev_pct,
                'ev_dollars': ev_dollars,
                'h_trap': h_trap,
                'a_trap': a_trap
            })
        except Exception as e:
            # Fallback for API failure
            results.append({
                'matchup': matchup_key,
                'side': 'ERR',
                'prob': 0,
                'odds': 0,
                'is_consensus': False,
                'is_stable': True, # Default to true for display
                'stake': 0,
                'ev_pct': 0,
                'ev_dollars': 0
            })
            continue

    # 6. Actionable Summary
    summary = "\n⚔️ **WAR ROOM COMMANDS**\n"
    high_edge = [r for r in results if r['ev_pct'] > 0.05 and r['stake'] > 0 and r['is_stable']]
    if not high_edge:
        summary += "1. **STAND DOWN**. No high-conviction edges found.\n"
    else:
        for r in high_edge[:2]:
            summary += f"1. **LOCK IN** {r['side']} ML (${r['stake']:.2f}) - Edge: {r['ev_pct']:.1%}\n"

    # 7. Output (Ultra-Compressed Mobile)
    output = f"🏟️ **NBA WAR ROOM (V4.0 - MOV)**\n"
    output += "```\n"
    output += f"{'GAME':<5} {'PK':<3} {'PR':<3} {'ST':<3} {'MOV'}\n"
    output += "—" * 23 + "\n"
    for r in sorted(results, key=lambda x: x['prob'], reverse=True):
        if not r['is_stable']:
            tag = "⚠️" 
        else:
            # Tag: 💎 (Consensus + High MOV Prob), ✅ (Consensus), ⚖️ (Split)
            tag = "💎" if (r['is_consensus'] and r['prob'] > 0.70) else "✅" if r['is_consensus'] else "⚖️"
        
        teams = r['matchup'].split('@')
        m_short = f"{teams[1][:2]}/{teams[0][:2]}" 
        
        # Display Prob and Predicted MOV
        mov_str = f"{r['pred_mov']:>+3.1f}" if 'pred_mov' in r else "N/A"
        # Trap detection logic
        teams = r['matchup'].split('@')
        is_h_pick = (r['side'][:2] == teams[1][:2])
        is_trap = (is_h_pick and r.get('h_trap', 0) > 0) or (not is_h_pick and r.get('a_trap', 0) > 0)
        trap_flag = " 🪤" if is_trap else ""
        
        output += f"{m_short:<5} {r['side'][:3]:<3} {r['prob']:>3.0%} {r['stake']:>3.1f} {mov_str}{trap_flag}\n"
    output += "—" * 23 + "\n"
    
    total_stake = sum(r['stake'] for r in results)
    total_ev_dollars = sum(r['ev_dollars'] for r in results)
    
    output += f"{'TOTAL':<5} {'--':<3} {'--':<3} {total_stake:>3.1f} {total_ev_dollars:>+3.1f}\n"
    output += "```\n"
    
    # 8. Add CLV Metric (Sharpness Index)
    clv_msg = "📈 **CLV:** 0.0% (No data)"
    log_path = "projects/nba_betting/data/betting_log.csv"
    if os.path.exists(log_path):
        try:
            log_df = pd.read_csv(log_path)
            if 'Closing_Odds' in log_df.columns:
                log_df['Implied'] = 1 / log_df['Odds']
                log_df['Closing_Implied'] = 1 / log_df['Closing_Odds']
                clv_edge = (log_df['Closing_Implied'] - log_df['Implied']).mean()
                clv_msg = f"📈 **Sharpness:** {clv_edge:>+5.1%} CLV"
            else:
                clv_msg = "📈 **Sharpness:** Waiting for Closing Odds data..."
        except:
            pass

    output += f"{clv_msg}\n"
    output += f"💰 **Total EV:** ${total_ev_dollars:.2f} | **Bank:** ${bankroll:.2f}\n"
    output += summary + "\n"
    output += f"💡 *MOV Sigma: {mov_sigma:.2f}*"
    
    return output

if __name__ == "__main__":
    print(get_dashboard())
