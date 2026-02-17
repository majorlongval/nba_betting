import requests
from bs4 import BeautifulSoup

def attempt_odds_scrape():
    url = "https://www.oddsportal.com/basketball/usa/nba/results/"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    
    print(f"Fetching {url}...")
    response = requests.get(url, headers=headers)
    
    if response.status_code != 200:
        print(f"Failed to fetch. Status code: {response.status_code}")
        return

    soup = BeautifulSoup(response.text, 'html.parser')
    
    # OddsPortal usually loads data via XHR/JSON, but let's check for table rows
    rows = soup.find_all('tr')
    print(f"Found {len(rows)} table rows.")
    
    for row in rows[:10]:
        print(row.text.strip())

if __name__ == "__main__":
    attempt_odds_scrape()
