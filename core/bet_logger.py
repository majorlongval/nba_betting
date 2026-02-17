import pandas as pd
import os
import datetime

def update_betting_log(game_id, team, odds, stake, model_prob, result=None):
    log_path = "projects/nba_betting/data/betting_log.csv"
    
    headers = ['date', 'game_id', 'team', 'odds', 'stake', 'model_prob', 'result', 'pnl']
    
    if not os.path.exists(log_path):
        df = pd.DataFrame(columns=headers)
    else:
        df = pd.read_csv(log_path)
        
    pnl = 0
    if result == 'WIN':
        pnl = stake * (odds - 1)
    elif result == 'LOSS':
        pnl = -stake
        
    new_entry = {
        'date': datetime.datetime.now().strftime('%Y-%m-%d'),
        'game_id': str(game_id),
        'team': team,
        'odds': odds,
        'stake': stake,
        'model_prob': f"{model_prob:.1%}",
        'result': result,
        'pnl': round(pnl, 2)
    }
    
    df = pd.concat([df, pd.DataFrame([new_entry])], ignore_index=True)
    df.to_csv(log_path, index=False)
    print(f"✅ Logged bet for {team} in {log_path}")

if __name__ == "__main__":
    # Test Entry
    update_betting_log("0022500757", "BOS", 1.65, 5.00, 0.537)
