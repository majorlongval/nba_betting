import pandas as pd
from nba_api.stats.endpoints import scoreboardv2
import datetime

def generate_dashboard():
    print("--- 🖥️ CLEANING WAR ROOM DASHBOARD ---")
    
    # Team ID Mapping
    team_map = {
        '1610612737': 'Hawks', '1610612738': 'Celtics', '1610612739': 'Cavaliers', 
        '1610612740': 'Pelicans', '1610612741': 'Bulls', '1610612742': 'Mavericks', 
        '1610612743': 'Nuggets', '1610612744': 'Warriors', '1610612745': 'Rockets', 
        '1610612746': 'Clippers', '1610612747': 'Lakers', '1610612748': 'Heat', 
        '1610612749': 'Bucks', '1610612750': 'Timberwolves', '1610612751': 'Nets', 
        '1610612752': 'Knicks', '1610612753': 'Magic', '1610612754': 'Pacers', 
        '1610612755': '76ers', '1610612756': 'Suns', '1610612757': 'Blazers', 
        '1610612758': 'Kings', '1610612759': 'Spurs', '1610612760': 'Thunder', 
        '1610612761': 'Raptors', '1610612762': 'Jazz', '1610612763': 'Grizzlies', 
        '1610612764': 'Wizards', '1610612765': 'Pistons', '1610612766': 'Hornets'
    }
    
    # 1. Fetch Live Data
    today = "2026-02-03"
    board = scoreboardv2.ScoreboardV2(game_date=today)
    games = board.game_header.get_data_frame()
    lines = board.line_score.get_data_frame()
    
    # 2. Define Active Bets
    active_bets = {
        '1610612748': {'type': 'ML', 'team': 'Heat', 'conf': 76.0},
        '1610612760': {'type': 'ML', 'team': 'Thunder', 'conf': 73.8},
        '1610612756': {'type': 'ML', 'team': 'Suns', 'conf': 68.7},
        '1610612738': {'type': 'SPREAD (-6.5)', 'team': 'Celtics', 'conf': 65.0}
    }
    
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <style>
            body {{ font-family: 'Inter', sans-serif; background: #0a0a0a; color: white; padding: 40px; }}
            .grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 25px; }}
            .card {{ background: #141414; border: 1px solid #222; border-radius: 16px; padding: 20px; position: relative; transition: 0.3s; }}
            .card.active {{ border: 2px solid #00ff88; box-shadow: 0 0 20px rgba(0, 255, 136, 0.15); }}
            .team-row {{ display: flex; justify-content: space-between; align-items: center; margin: 10px 0; }}
            .team-info {{ display: flex; align-items: center; gap: 12px; font-weight: 700; font-size: 18px; }}
            .score {{ font-size: 28px; font-weight: 900; color: #00ff88; }}
            .bet-badge {{ background: #00ff88; color: black; font-size: 11px; font-weight: 900; padding: 4px 10px; border-radius: 20px; position: absolute; top: -12px; left: 20px; text-transform: uppercase; }}
            .logo {{ width: 35px; height: 35px; filter: drop-shadow(0 0 5px rgba(255,255,255,0.1)); }}
            .status {{ font-size: 12px; color: #555; font-weight: 600; margin-bottom: 15px; }}
            .conf-track {{ height: 6px; background: #222; border-radius: 10px; margin-top: 20px; overflow: hidden; }}
            .conf-fill {{ height: 100%; background: linear-gradient(90deg, #00ff88, #00bdff); }}
            h1 {{ font-weight: 900; letter-spacing: -1px; margin-bottom: 30px; display: flex; justify-content: space-between; }}
        </style>
    </head>
    <body>
        <h1><span>WAR ROOM DASHBOARD</span> <span style='color:#555; font-size: 18px;'>BANKROLL: $99.86</span></h1>
        <div class="grid">
    """

    seen_games = set()
    for _, game in games.iterrows():
        gid = game['GAME_ID']
        if gid in seen_games: continue
        seen_games.add(gid)
        
        h_id = str(game['HOME_TEAM_ID'])
        a_id = str(game['VISITOR_TEAM_ID'])
        
        h_name = team_map.get(h_id, h_id)
        a_name = team_map.get(a_id, a_id)
        
        # Get Scores
        h_score = "0"
        a_score = "0"
        game_lines = lines[lines['GAME_ID'] == gid]
        if not game_lines.empty:
            hs = game_lines[game_lines['TEAM_ID'] == int(h_id)]['PTS'].iloc[0]
            as_ = game_lines[game_lines['TEAM_ID'] == int(a_id)]['PTS'].iloc[0]
            h_score = str(int(hs)) if pd.notnull(hs) else "0"
            a_score = str(int(as_)) if pd.notnull(as_) else "0"

        # Bet Logic
        bet_label = ""
        conf = 0
        is_active = False
        
        if h_id in active_bets:
            bet_label = f"{active_bets[h_id]['type']} on {active_bets[h_id]['team']}"
            conf = active_bets[h_id]['conf']
            is_active = True
        elif a_id in active_bets:
            bet_label = f"{active_bets[a_id]['type']} on {active_bets[a_id]['team']}"
            conf = active_bets[a_id]['conf']
            is_active = True

        card_style = "active" if is_active else ""
        badge = f'<div class="bet-badge">{bet_label}</div>' if is_active else ""
        
        html += f"""
        <div class="card {card_style}">
            {badge}
            <div class="status">{game['GAME_STATUS_TEXT']}</div>
            <div class="team-row">
                <div class="team-info">
                    <img src="https://cdn.nba.com/logos/nba/{a_id}/primary/L/logo.svg" class="logo">
                    {a_name}
                </div>
                <div class="score">{a_score}</div>
            </div>
            <div class="team-row">
                <div class="team-info">
                    <img src="https://cdn.nba.com/logos/nba/{h_id}/primary/L/logo.svg" class="logo">
                    {h_name}
                </div>
                <div class="score">{h_score}</div>
            </div>
            <div class="conf-track">
                <div class="conf-fill" style="width: {conf}%"></div>
            </div>
        </div>
        """

    html += "</div></body></html>"
    
    with open("projects/nba_betting/dashboard.html", "w") as f:
        f.write(html)

if __name__ == "__main__":
    generate_dashboard()
