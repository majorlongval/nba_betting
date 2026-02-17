import pandas as pd
import numpy as np
from nba_api.stats.endpoints import leaguegamelog, boxscoresummaryv2
import time

def micro_exp_scoring_flow():
    print("--- 🔬 MICRO-EXPERIMENT: 1ST QUARTER FLOW VS. TOTALS (IDEA E) ---")
    
    # 1. Fetch recent games
    log = leaguegamelog.LeagueGameLog(season='2024-25', season_type_all_star='Regular Season')
    df = log.get_data_frames()[0]
    
    # Pair them
    df['is_home'] = df['MATCHUP'].str.contains('vs.')
    home = df[df['is_home']].copy().head(20) # Sample 20 for quick result
    
    results = []
    print(f"Sampling {len(home)} games from 2024-25...")
    
    for _, game in home.iterrows():
        gid = game['GAME_ID']
        try:
            # Get Quarter Scores
            box = boxscoresummaryv2.BoxScoreSummaryV2(game_id=gid)
            linescore = box.line_score.get_data_frame()
            
            # 1Q Total
            q1_pts = linescore['PTS_QTR1'].sum()
            total_pts = linescore['PTS'].sum()
            
            results.append({
                'game_id': gid,
                'q1_pts': q1_pts,
                'total_pts': total_pts
            })
            time.sleep(0.6) # API throttle
        except: pass
        
    res_df = pd.DataFrame(results)
    if res_df.empty: return
    
    # 2. Analysis
    avg_q1 = res_df['q1_pts'].mean()
    avg_total = res_df['total_pts'].mean()
    
    print(f"\nAverage 1Q Total: {avg_q1:.1f}")
    print(f"Average Game Total: {avg_total:.1f}")
    
    # High scoring 1Q threshold
    high_q1 = avg_q1 + 5
    
    high_q1_games = res_df[res_df['q1_pts'] >= high_q1]
    low_q1_games = res_df[res_df['q1_pts'] < high_q1]
    
    print(f"\n[SCORING PERSISTENCE]")
    print(f"Games with High 1Q (>= {high_q1:.1f}): {len(high_q1_games)}")
    print(f"Average Total for High 1Q: {high_q1_games['total_pts'].mean():.1f}")
    print(f"Average Total for Normal 1Q: {low_q1_games['total_pts'].mean():.1f}")
    
    # Regression to the mean check
    # If 1Q is high, does the rest of the game stay high?
    high_q1_games['rest_of_game'] = high_q1_games['total_pts'] - high_q1_games['q1_pts']
    low_q1_games['rest_of_game'] = low_q1_games['total_pts'] - low_q1_games['q1_pts']
    
    print(f"\n[REGRESSION CHECK]")
    print(f"Rest-of-Game Avg (High 1Q): {high_q1_games['rest_of_game'].mean():.1f}")
    print(f"Rest-of-Game Avg (Low 1Q):  {low_q1_games['rest_of_game'].mean():.1f}")

if __name__ == "__main__":
    micro_exp_scoring_flow()
