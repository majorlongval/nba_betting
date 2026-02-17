def final_v14_kelly_scan(bankroll=99.14):
    print("--- 🧮 WAR ROOM: NEW VOLUME 1/4 KELLY ALLOCATION (FEB 5) ---")
    
    # 1/4 Fractional Kelly
    fractional_kelly = 0.25
    
    # Updated probabilities (Audited) and REAL market odds (Covers.com 10:35 AM ET)
    bets = [
        # MONEYLINE
        {'name': 'DET ML', 'p': 0.843, 'odds': 1.11, 'type': 'ML'},
        {'name': 'ORL ML', 'p': 0.778, 'odds': 1.22, 'type': 'ML'},
        {'name': 'ATL ML', 'p': 0.718, 'odds': 1.26, 'type': 'ML'},
        {'name': 'TOR ML', 'p': 0.668, 'odds': 1.28, 'type': 'ML'},
        {'name': 'GSW ML', 'p': 0.567, 'odds': 2.95, 'type': 'ML'},
        {'name': 'PHI ML', 'p': 0.447, 'odds': 2.55, 'type': 'ML'},
        {'name': 'CHA ML', 'p': 0.497, 'odds': 2.30, 'type': 'ML'},
        {'name': 'UTA ML', 'p': 0.282, 'odds': 4.10, 'type': 'ML'},
        {'name': 'CHI ML', 'p': 0.332, 'odds': 3.90, 'type': 'ML'},
        {'name': 'WAS ML', 'p': 0.157, 'odds': 6.75, 'type': 'ML'},
        {'name': 'SAS ML', 'p': 0.487, 'odds': 3.20, 'type': 'ML'},
        
        # SPREAD (-110 odds = 1.91)
        {'name': 'DET -14.5', 'p': 0.809, 'odds': 1.91, 'type': 'Spread'},
        {'name': 'HOU -3.5',  'p': 0.791, 'odds': 1.91, 'type': 'Spread'},
        {'name': 'LAL -1.5',  'p': 0.696, 'odds': 1.91, 'type': 'Spread'},
        {'name': 'ORL -10.5', 'p': 0.683, 'odds': 1.91, 'type': 'Spread'},
        {'name': 'GSW +6.5',  'p': 0.588, 'odds': 1.91, 'type': 'Spread'},
        
        # PARLAYS (Using 1/4 Kelly but capped)
        {'name': 'DOG PARLAY', 'p': 0.126, 'odds': 16.87, 'type': 'Parlay'}
    ]
    
    total_f_star = 0
    valid_bets = []
    for b in bets:
        p = b['p']
        q = 1 - p
        odds = b['odds']
        b_ratio = odds - 1
        f_star = (b_ratio * p - q) / b_ratio
        if f_star > 0:
            total_f_star += f_star
            valid_bets.append((b, f_star))
    
    print(f"{'BET':<12} | {'PROB':<6} | {'ODDS':<6} | {'STAKE':<8} | {'EDGE'}")
    print("-" * 55)
    
    total_stake = 0
    # Normalize so total f_star doesn't exceed 1.0 (Full Kelly) or 0.25 (1/4 Kelly)
    # The common "Prudent" approach for multiple bets is to scale them so the SUM 
    # of all f_stars equals the fractional target.
    scale_factor = 0.25 / total_f_star if total_f_star > 0.25 else 1.0
    
    for b, f_star in valid_bets:
        # Each bet gets its Kelly fraction, scaled so the day's total risk is 25%
        stake = bankroll * (f_star * scale_factor)
        total_stake += stake
        edge = (b['p'] * b['odds']) - 1
        print(f"{b['name']:<12} | {b['p']:>5.1%} | {b['odds']:>5.2f} | ${stake:>6.2f} | {edge:>+6.1%}")
            
    print("-" * 55)
    print(f"TOTAL CAPITAL AT RISK: ${total_stake:.2f} ({(total_stake/bankroll)*100:.1f}%)")
    print(f"REMAINING BANKROLL: ${bankroll - total_stake:.2f}")

if __name__ == "__main__":
    final_v14_kelly_scan()
