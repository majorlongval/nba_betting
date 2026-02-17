import pandas as pd

def calculate_kelly_bets(bankroll=105.50):
    print("--- 🧮 WAR ROOM: AUTOMATED KELLY CRITERION ENGINE ---")
    
    # Kelly Formula: f = (bp - q) / b
    # b = decimal odds - 1
    # p = calibrated win probability
    # q = 1 - p
    # We use Quarter-Kelly (0.25 multiplier) for NBA volatility safety.
    
    fractional_kelly = 0.25
    
    bets = [
        {
            'name': 'Knicks ML',
            'odds': 1.40,
            'p': 0.781, # V1 is perfectly calibrated
            'brain': 'Moneyline V1'
        },
        {
            'name': 'Raptors ML',
            'odds': 2.10, # Estimate, awaiting screenshot
            'p': 0.594, # V1 is perfectly calibrated
            'brain': 'Moneyline V1'
        },
        {
            'name': 'Knicks -3.5 (Alt)',
            'odds': 1.59,
            'p': 0.571, # V5.2 strict holdout calibrated rate
            'brain': 'Spread V5.2'
        }
    ]
    
    print(f"\n{'BET':<15} | {'WIN %':<8} | {'ODDS':<6} | {'KELLY %':<10} | {'STAKE ($)'}")
    print("-" * 60)
    
    for b in bets:
        decimal_odds = b['odds']
        p = b['p']
        q = 1 - p
        profit_ratio = decimal_odds - 1
        
        # Standard Kelly
        f_star = (profit_ratio * p - q) / profit_ratio
        
        # Applied Bet (Fractional)
        if f_star > 0:
            applied_fraction = f_star * fractional_kelly
            stake = bankroll * applied_fraction
            verdict = f"{applied_fraction:>9.1%} | ${stake:>8.2f}"
        else:
            verdict = f"{'PASS':>9} | $    0.00 (No Edge)"
            
        print(f"{b['name']:<15} | {p:>7.1%} | {decimal_odds:>6.2f} | {verdict}")

if __name__ == "__main__":
    calculate_kelly_bets()
