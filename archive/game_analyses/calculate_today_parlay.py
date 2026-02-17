import numpy as np

def calculate_parlay():
    # Model probabilities (Calibrated)
    p_was = 0.527
    p_bos = 0.684
    p_tor = 0.848
    
    # Mise-o-jeu Odds
    o_was = 4.50
    o_bos = 1.61
    o_tor = 1.33
    
    # Independent probability of parlay winning
    p_parlay = p_was * p_bos * p_tor
    o_parlay = o_was * o_bos * o_tor
    
    # Kelly Formula: f = (bp - q) / b
    b = o_parlay - 1
    q = 1 - p_parlay
    f = (b * p_parlay - q) / b
    
    # Stake for $85.84 bankroll with 0.25x Kelly
    bankroll = 85.84
    stake = bankroll * f * 0.25
    
    print(f"Parlay Win Prob: {p_parlay:.2%}")
    print(f"Parlay Odds: {o_parlay:.2f}")
    print(f"Expected ROI: {(p_parlay * o_parlay - 1):.2%}")
    print(f"Full Kelly Stake: {f:.2%}")
    print(f"Quarter-Kelly Stake: ${stake:.2f}")

if __name__ == "__main__":
    calculate_parlay()
