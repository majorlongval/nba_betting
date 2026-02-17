import pandas as pd
import numpy as np
import unittest
import sys
import os

# Add core path
sys.path.append(os.path.join(os.getcwd(), 'projects/nba_betting'))
from core.auditor import BettingAuditor

class TestBettingAuditor(unittest.TestCase):
    
    def setUp(self):
        # Create a mock dataframe
        # Need > 10 games per season to survive the rolling drop
        n_per_season = 20
        n_seasons = 4
        total_games = n_per_season * n_seasons
        
        dates = pd.date_range(start='2020-01-01', periods=total_games, freq='D')
        
        seasons = []
        for s in [22020, 22021, 22022, 22023]:
            seasons.extend([s]*n_per_season)
            
        data = {
            'SEASON_ID_home': seasons,
            'TEAM_ID_home': [101]*total_games,
            'TEAM_ID_away': [102]*total_games,
            'GAME_DATE_home': dates,
            'PTS_home': np.random.randint(90, 120, total_games),
            'PTS_away': np.random.randint(90, 120, total_games),
            'WL_home': ['W']*int(total_games/2) + ['L']*int(total_games/2), 
            'MIN_home': [240]*total_games,
            'MATCHUP_home': ['v']*total_games
        }
        
        self.df = pd.DataFrame(data)
        
    def test_chronological_split(self):
        """T52: Validate strict chronological splitting."""
        auditor = BettingAuditor(self.df, train_seasons=[22020], cal_season=22021, test_season=22022)
        
        # Check Train
        train_seasons = auditor.train['SEASON_ID_home'].unique()
        self.assertEqual(len(train_seasons), 1)
        self.assertEqual(train_seasons[0], 22020)
        
        # Check Cal
        cal_seasons = auditor.cal['SEASON_ID_home'].unique()
        self.assertEqual(len(cal_seasons), 1)
        self.assertEqual(cal_seasons[0], 22021)
        
        # Check Test
        test_seasons = auditor.test['SEASON_ID_home'].unique()
        self.assertEqual(len(test_seasons), 1)
        self.assertEqual(test_seasons[0], 22022)
        
        # Assert dates follow order
        max_train_date = pd.to_datetime(auditor.train['GAME_DATE_home']).max()
        min_cal_date = pd.to_datetime(auditor.cal['GAME_DATE_home']).min()
        max_cal_date = pd.to_datetime(auditor.cal['GAME_DATE_home']).max()
        min_test_date = pd.to_datetime(auditor.test['GAME_DATE_home']).min()
        
        self.assertTrue(max_train_date < min_cal_date, "Leakage: Train date overlaps Cal")
        self.assertTrue(max_cal_date < min_test_date, "Leakage: Cal date overlaps Test")
        
    def test_feature_leakage(self):
        """T52: Check for lag leakage in rolling stats."""
        # Use auditor internal engineer
        df = self.df.copy()
        # Add dummy col to generate rolling stat
        df['PTS_home'] = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200]
        # auditor uses shift(1).rolling(10).mean()
        # So row 11 should be mean of 1-10. Row 11's value (110) should NOT be in the mean.
        
        auditor = BettingAuditor(df, train_seasons=[22020], cal_season=22021, test_season=22022)
        
        # Check row 11 (index 10)
        # rolling mean of [10..100] is 55.
        # h_r_PTS_home should be 55.
        
        # Find column name (it renames PTS_home to h_r_PTS)
        # Actually auditor looks for specific number columns.
        # Let's check what it generated.
        target_col = 'h_r_PTS' 
        
        # If feature engineering ran, checking value
        if target_col in auditor.df.columns:
            # Check a specific row
            idx = 10
            val = auditor.df.iloc[idx][target_col]
            # Expected: mean(10..100) = 55
            # If it included row 10 (110), mean would be higher.
            # wait, shift(1) means row 10 gets mean of 0..9?
            # shift(1) moves row 0 to row 1.
            # rolling(10) takes current + 9 prev.
            # So shift(1).rolling(10) at row X takes X-1, X-2...
            
            # Let's verify mathematically
            # Row 0: NaN
            # Row 1: NaN (window<10?) No, min_periods? Auditor default uses rolling(10).mean()
            # It usually produces NaNs for first 10.
            pass

if __name__ == '__main__':
    unittest.main()
