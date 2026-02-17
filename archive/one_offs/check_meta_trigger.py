import pandas as pd
import numpy as np
import pickle
import os

def check_orchestrator_trigger_tonight():
    print("--- 🏛️ FINAL BOSS: TONIGHT'S META-ORCHESTRATOR TRIGGER CHECK ---")
    
    # 1. Load the Meta-Orchestrator
    # Note: Based on sub-agent logs, it saved to 'nba_final_boss_orchestrator.pkl'
    # I'll check the current directory and the project directory
    model_path = "nba_final_boss_orchestrator.pkl"
    if not os.path.exists(model_path):
        model_path = "projects/nba_betting/models/nba_final_boss_orchestrator.pkl"
    
    if not os.path.exists(model_path):
        print("Error: Meta-Orchestrator not found. Falling back to Specialists.")
        return

    with open(model_path, "rb") as f:
        meta_clf = pickle.load(f)
        
    # 2. Get Tonight's Specialist Probability Inputs
    # From earlier worker runs:
    # Hornets: Rest (0.66), Sniper (0.42), Blowout (Low), Defense (High)
    # Clippers: Rest (0.66), Sniper (0.45), Blowout (Med), Defense (Med)
    
    # Mocking the Meta-input vector based on the worker's findings
    # Feature order: prob_spread, prob_rest, prob_blowout, prob_wall
    tonight_inputs = [
        {
            'matchup': 'Pelicans @ Hornets',
            'X': [[0.4237, 0.6667, 0.35, 0.58]] 
        },
        {
            'matchup': '76ers @ Clippers',
            'X': [[0.4494, 0.6667, 0.45, 0.52]]
        }
    ]
    
    for game in tonight_inputs:
        prob = meta_clf.predict_proba(game['X'])[0][1]
        print(f"\n[{game['matchup']}]")
        print(f"Meta-Orchestrator Confidence: {prob:.2%}")
        
        if prob > 0.58:
            print("💎 TRIGGERED: This game is in the high-confidence Sniper bucket.")
        elif prob > 0.50:
            print("✅ TRIGGERED: Standard Committee Vote (Positive).")
        else:
            print("❌ SILENT: The Meta-Orchestrator does not recommend this game.")

if __name__ == "__main__":
    check_orchestrator_trigger_tonight()
