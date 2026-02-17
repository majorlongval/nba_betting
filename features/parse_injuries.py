import sys
import re

def parse_markdown_injuries(text):
    print("--- 🏥 JARVIS SCOUT: PARSING LIVE INJURY REPORTS ---")
    
    # Split by team headers: #### /nba/teams/XXX/team-name/
    teams = re.split(r'#### /nba/teams/[A-Z]+/', text)
    
    injury_data = []
    
    for team_blob in teams[1:]: # Skip the first bit before the first team
        # First line is team-name/
        lines = team_blob.strip().split('\n')
        # CBS URL pattern is /nba/teams/XXX/team-name/
        # We split by / and take the 4th element (index 3) for team-name
        try:
            team_header = team_blob.split('\n')[0].strip('/').split('/')[-1].replace('-', ' ').title()
        except:
            team_header = "Unknown"
        
        # Look for player blocks
        # Format: [O. Okongwu](/nba/players/...) [Onyeka Okongwu](/nba/players/...) \n C \n Date \n Reason \n Status
        
        # A player block usually starts with a link
        player_matches = re.finditer(r'\[([^\]]+)\]\(/nba/players/[^)]+\)', team_blob)
        
        for match in player_matches:
            # We want the full name, which is usually the second link in the pair
            # But let's just grab the text after the match
            start_pos = match.end()
            # The next few lines contain position, date, injury, status
            metadata = team_blob[start_pos:].strip().split('\n')
            
            if len(metadata) >= 5:
                player_name = match.group(1)
                # If there's a second [Name] immediately after, use that for full name
                second_link = re.match(r'\[([^\]]+)\]\(/nba/players/[^)]+\)', team_blob[start_pos:])
                if second_link:
                    player_name = second_link.group(1)
                    metadata = team_blob[start_pos + second_link.end():].strip().split('\n')

                position = metadata[0].strip()
                # Skip date metadata[1]
                injury = metadata[2].strip()
                status = metadata[3].strip()
                
                injury_data.append({
                    'TEAM': team_header,
                    'PLAYER': player_name,
                    'POSITION': position,
                    'INJURY': injury,
                    'STATUS': status
                })
                
    return injury_data

if __name__ == "__main__":
    if len(sys.argv) > 1:
        with open(sys.argv[1], 'r') as f:
            text = f.read()
        results = parse_markdown_injuries(text)
        for r in results:
            print(f"[{r['TEAM']}] {r['PLAYER']} ({r['POSITION']}): {r['STATUS']}")
