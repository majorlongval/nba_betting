import os
import zipfile
import json
import pandas as pd
import numpy as np
import pickle

# --- NBA WAR ROOM: BATCH BET ANALYZER ---
# This script handles ZIP payloads of betting lines and prepares Kelly allocations.

class WarRoomAnalyzer:
    def __init__(self, bankroll=99.14):
        self.bankroll = bankroll
        self.market_data = []
        self.load_models()

    def load_models(self):
        # Load the latest champions
        try:
            with open('projects/nba_betting/models/master_brain_v15_hybrid.pkl', 'rb') as f:
                self.ml_brain = pickle.load(f)
            with open('projects/nba_betting/models/master_brain_v14_committee.pkl', 'rb') as f:
                self.spread_brain = pickle.load(f)
        except Exception as e:
            print(f"Warning: Models failed to load. {e}")

    def unzip_payload(self, zip_path, extract_to='projects/nba_betting/temp_scan'):
        if not os.path.exists(extract_to):
            os.makedirs(extract_to)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print(f"Successfully unzipped payload to {extract_to}")
        return extract_to

    def calculate_kelly(self, p, odds, fractional=0.25):
        """
        Standard Kelly Formula: f = (bp - q) / b
        b = decimal odds - 1
        p = win probability
        q = 1 - p
        """
        b = odds - 1
        q = 1 - p
        if b <= 0: return 0
        f_star = (b * p - q) / b
        return max(0, f_star * fractional)

    def process_matchup(self, matchup_name, odds_dict, calibrated_p_ml, calibrated_p_spread):
        """
        Processes a single matchup and determines the best Kelly entry point.
        """
        results = []
        
        # 1. Evaluate Moneyline
        if 'ml' in odds_dict:
            ml_stake = self.calculate_kelly(calibrated_p_ml, odds_dict['ml'])
            results.append({
                'type': 'Moneyline',
                'team': matchup_name,
                'odds': odds_dict['ml'],
                'win_prob': calibrated_p_ml,
                'stake_pct': ml_stake,
                'stake_usd': self.bankroll * ml_stake
            })

        # 2. Evaluate Spreads
        if 'spreads' in odds_dict:
            for line, odds in odds_dict['spreads'].items():
                # We'd typically re-run the brain for each alt-line here.
                # For this tool, we assume calibrated_p_spread is for the specific line.
                spread_stake = self.calculate_kelly(calibrated_p_spread, odds)
                results.append({
                    'type': 'Spread',
                    'line': line,
                    'odds': odds,
                    'win_prob': calibrated_p_spread,
                    'stake_pct': spread_stake,
                    'stake_usd': self.bankroll * spread_stake
                })
        
        return results

    def generate_report(self, all_bets):
        report = "# ⚔️ NBA WAR ROOM: BATTLE PLAN\n\n"
        report += f"**Current Bankroll:** ${self.bankroll:.2f}\n\n"
        
        # Sort by Stake USD (descending)
        all_bets.sort(key=lambda x: x['stake_usd'], reverse=True)
        
        report += "## 🎯 RECOMMENDED PLAYS\n\n"
        if not all_bets or sum(b['stake_usd'] for b in all_bets) == 0:
            report += "No value plays detected. **PASS** on the slate.\n"
        else:
            for b in all_bets:
                if b['stake_usd'] > 0:
                    type_str = f"{b['type']} ({b.get('line', '')})" if b['type'] == 'Spread' else "Moneyline"
                    report += f"### {b['team']} {type_str}\n"
                    report += f"- **Stake:** ${b['stake_usd']:.2f} ({b['stake_pct']:.1%})\n"
                    report += f"- **Odds:** {b['odds']:.2f}\n"
                    report += f"- **Win Prob:** {b['win_prob']:.1%}\n"
                    report += f"- **Reasoning:** [EXPERT BASKETBALL OPINION PLACEHOLDER]\n\n"
        
        return report

# Usage Example:
# analyzer = WarRoomAnalyzer()
# path = analyzer.unzip_payload('payload.zip')
# ... Jarvis extracts data from images ...
# bets = analyzer.process_matchup('Raptors', {'ml': 2.15}, 0.594, 0.50)
# print(analyzer.generate_report(bets))
