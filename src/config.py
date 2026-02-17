"""
Central configuration for the NBA betting system.
All magic numbers, paths, and settings live here.
"""
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = PROJECT_ROOT / "plots"

# Temporal splits for validation (NBA seasons run Oct-June)
SPLITS = {
    "train": {"start": "2007-10-01", "end": "2020-09-30"},
    "validate": {"start": "2020-10-01", "end": "2021-09-30"},
    "calibrate": {"start": "2021-10-01", "end": "2022-09-30"},
    "holdout": {"start": "2022-10-01", "end": "2023-09-30"},
}

# Rolling feature windows
ROLLING_WINDOWS = [5, 10]

# Stats columns to compute rolling averages for
STAT_COLS = [
    "PTS", "FG_PCT", "FG3_PCT", "FT_PCT",
    "OREB", "DREB", "REB", "AST", "STL", "BLK", "TOV", "PLUS_MINUS",
    "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "PF",
]

# Kelly criterion settings (units-based)
KELLY_FRACTION = 0.25
MIN_EDGE = 0.02
MAX_BET_UNITS = 5.0
MIN_BET_UNITS = 0.5

# Model settings
RANDOM_SEED = 42

# Team name mapping: oddsData.csv full names -> NBA API abbreviations
TEAM_NAME_TO_ABBREV = {
    "Atlanta": "ATL", "Boston": "BOS", "Brooklyn": "BKN", "Charlotte": "CHA",
    "Chicago": "CHI", "Cleveland": "CLE", "Dallas": "DAL", "Denver": "DEN",
    "Detroit": "DET", "Golden State": "GSW", "Houston": "HOU", "Indiana": "IND",
    "LA Clippers": "LAC", "LA Lakers": "LAL", "Memphis": "MEM", "Miami": "MIA",
    "Milwaukee": "MIL", "Minnesota": "MIN", "New Orleans": "NOP",
    "New York": "NYK", "Oklahoma City": "OKC", "Orlando": "ORL",
    "Philadelphia": "PHI", "Phoenix": "PHX", "Portland": "POR",
    "Sacramento": "SAC", "San Antonio": "SAS", "Toronto": "TOR",
    "Utah": "UTA", "Washington": "WAS",
    "New Jersey": "NJN", "Seattle": "SEA",
}
ABBREV_TO_TEAM_NAME = {v: k for k, v in TEAM_NAME_TO_ABBREV.items()}
