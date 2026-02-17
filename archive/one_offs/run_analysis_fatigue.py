from star_power_index import get_star_power_fatigue
import time
import json
import os

def run_fatigue_for_matchup(home_id, home_name, away_id, away_name):
    h_fatigue = get_star_power_fatigue(home_id, home_name)
    time.sleep(1)
    a_fatigue = get_star_power_fatigue(away_id, away_name)
    
    return h_fatigue, a_fatigue

if __name__ == "__main__":
    # Pelicans (1610612740) vs Hornets (1610612766)
    h_f, a_f = run_fatigue_for_matchup(1610612766, "Hornets", 1610612740, "Pelicans")
    print(json.dumps({'home': h_f, 'away': a_f}, indent=2))
