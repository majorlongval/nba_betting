# OddsPortal Scraping Documentation

## Target
- **URL**: `https://www.oddsportal.com/basketball/usa/nba-2024-2025/results/`
- **Objective**: Scrape all game results and closing moneyline odds for the 2024-2025 NBA season.

## Navigation Logic
- **Pagination**: The site uses a "Next" button pagination.
  - **Selector**: `Array.from(document.querySelectorAll('a, button')).find(el => el.textContent.trim() === 'Next')`
  - **Action**: Click the element.
  - **Wait**: A delay of 3-5 seconds is required after clicking to allow the new rows to load.
  - **URL Structure**: `#/page/{n}/` (e.g., `#/page/2/`). Navigating directly to these URLs also works but requires a full page load.

## Data Extraction Logic
- **Container**: Game rows are identified by `div[data-testid="game-row"]`.
- **Date**: Dates are headers (not inside the game row).
  - **Logic**: Iterate through siblings or check `previousElementSibling`. Headers usually have classes like `.bg-black-main`, `.bg-gray-dark`, or `.w-full.bg-gray-medium`.
  - **Format**: Regex `/\d{2} [A-Z][a-z]{2} \d{4}/` (e.g., "06 Apr 2025"). "Yesterday" and "Today" must be handled relative to the scrape date.
- **Teams**:
  - **Selector**: `.participant-name`
  - **Index 0**: Home Team
  - **Index 1**: Away Team
- **Score**:
  - **Selector**: `.text-gray-dark.relative.flex` (text content, typically "112–98").
- **Odds (Average)**:
  - **Selector**: `[data-testid*="odd-container"] p`
  - **Index 0**: Home Odds
  - **Index 1**: Away Odds

## CSV Structure
- **File**: `projects/nba_betting/data/oddsportal_ml_2024_2025.csv`
- **Columns**:
  1. `Date`: Game date.
  2. `Home Team`: Name of home team.
  3. `Away Team`: Name of away team.
  4. `Score`: Final score (Home-Away).
  5. `Avg_Home`: Average Moneyline odds for Home.
  6. `Avg_Away`: Average Moneyline odds for Away.
  7. `bet365_Home`, `bet365_Away`: Specific bookmaker odds (currently placeholder).
  8. `Pinnacle_Home`, `Pinnacle_Away`: Specific bookmaker odds (currently placeholder).
  9. `1xBet_Home`, `1xBet_Away`: Specific bookmaker odds (currently placeholder).

## Notes
- **Duplicates**: Pagination sometimes retains previous rows or loads overlapping content. Post-processing deduplication by URL or Date+Team is recommended.
- **Anti-Bot**: 3-second delay is minimal; standard human behavior emulation is advised.
