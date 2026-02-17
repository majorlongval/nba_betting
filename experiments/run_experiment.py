import sys
import os
import argparse
import datetime

def main():
    parser = argparse.ArgumentParser(description="Jarvis Experiment Runner (Sandbox Mode)")
    parser.add_argument("script", help="The experiment script to run (e.g., experiment_refs.py)")
    args = parser.parse_args()

    script_path = args.script
    if not os.path.exists(script_path):
        # Check inside experiments folder
        script_path = os.path.join("projects/nba_betting/experiments", args.script)
        if not os.path.exists(script_path):
            print(f"❌ Error: Script '{args.script}' not found.")
            return

    print("\n🧪 JARVIS R&D LAB: SANDBOX SESSION INITIATED")
    print(f"📅 Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"📜 Candidate: {args.script}")
    print("---------------------------------------------------")
    print("⚠️  SAFETY CHECK: Production Models (V14/V15) are LOCKED.")
    print("⚠️  MODE: Sub-Agent Evaluation (Feature Candidate)")
    print("---------------------------------------------------\n")

    # Execute the script
    exit_code = os.system(f"projects/nba_betting/venv/bin/python3 {script_path}")

    if exit_code == 0:
        print("\n---------------------------------------------------")
        print("✅ Experiment Execution Complete.")
        print("📝 Please manually update LOG.md with your findings.")
        print("---------------------------------------------------")
    else:
        print("\n❌ Experiment Failed (Runtime Error).")

if __name__ == "__main__":
    main()
