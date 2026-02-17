# 🧪 JARVIS EXPERIMENT PROTOCOL
*Defining the boundary between "Crazy Ideas" and "Production Code".*

## 1. THE PHILOSOPHY: SUB-AGENTS VS. THE BRAIN
To avoid confusion (and breaking the bankroll), we strictly separate **R&D** from **Production**.

- **The Master Brain (Production):** This is the XGBoost/DNN that bets real money. It is stable. It is versioned (V14, V15). It relies on a fixed set of "Approved Features."
- **Experiments (R&D):** These are **Sub-Agents**. They are isolated scripts that try to predict the outcome using *one specific hypothesis* (e.g., "Refs," "Fatigue," "Shadow Score").

**Rule #1:** An experiment NEVER replaces the Brain. It applies for a job *at* the Brain.
**Rule #2:** An experiment succeeds if its output (a single new feature column) improves the Brain's accuracy by >0.5% on holdout data.

## 2. THE WORKFLOW

### Phase A: Isolation (The Sandbox)
1. Create a new script in `experiments/` (e.g., `agent_refs.py`).
2. The agent must output a **Signal**: A float between -1.0 (Home Loss) and +1.0 (Home Win), or a specific metric (e.g., "Ref Bias Score").
3. Run the agent against historical data.
4. **Output:** A CSV column `agent_ref_score`.

### Phase B: The Interview (Validation)
1. We feed this new `agent_ref_score` column into a temporary copy of the Master Brain.
2. We retrain the Brain with `Old Features + New Feature`.
3. **Compare:**
   - **Baseline V14 Precision:** 54.1%
   - **V14 + Ref Agent Precision:** ???
4. If `New > Baseline`, the Agent is **HIRED**.

### Phase C: Integration (Production)
1. The logic from `agent_refs.py` is copied into the `get_team_rolling()` or `get_live_odds()` pipeline in `war_room_master.py`.
2. The Master Brain version increments (V14 -> V15).

## 3. HOW TO RUN AN EXPERIMENT
Use the automated runner to keep logs clean.

```bash
python3 projects/nba_betting/experiments/run_experiment.py --agent agent_refs --years 2023-2024
```

This will:
1. Run the agent on historical data.
2. Calculate its standalone correlation.
3. Attempt a "Mock Merger" with the Brain.
4. Log results to `experiments/LOG.md`.

---
*Created Feb 5, 2026 - To ensure clear translation of intent.*
