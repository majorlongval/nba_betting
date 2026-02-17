import joblib
import sys
import os

# Add core path
sys.path.append(os.path.join(os.getcwd(), 'projects/nba_betting'))

def check_stats():
    print("--- 🔍 CHECKING T32 TOTALS ENGINE STATS ---")
    
    # path = "projects/nba_betting/models/totals_v2_deep_memory.pkl"
    path = "projects/nba_betting/models/totals_brain_v2_committee.pkl"
    
    if not os.path.exists(path):
        print(f"❌ Model not found at {path}")
        return
        
    package = joblib.load(path)
    print(f"✅ Model Package Loaded from {path}")
    print(f"   Keys: {list(package.keys())}")
    
    if 'model' in package:
        print(f"   Model Type: {type(package['model'])}")
    if 'features' in package:
        print(f"   Features: {len(package['features'])}")

if __name__ == "__main__":
    check_stats()
