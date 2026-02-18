# NBA Betting Project — Persistent Memory

## Python Environment
- **Always use `/opt/homebrew/bin/python3` to create the venv** (Apple Silicon arm64)
- `/usr/local/bin/python3.12` is Rosetta x86_64 — XGBoost fails with libomp error
- Correct: `_venv/bin/python3` (after creating with `/opt/homebrew/bin/python3 -m venv _venv`)
- Install: `_venv/bin/pip install -r requirements.txt`

## Project State (as of 2026-02-18)
- **Phase 6 complete.** See PLAN.md for full history.
- **Core finding across Phases 1–6**: Every feature computable from box scores (raw stats, sub-agents, ORTG/DRTG/Four Factors) is already priced into the market. Cannot beat market implied probability using historical data alone.
- **Best model**: v4 XGBoost — 64.3% acc, 0.6362 log loss on holdout (2022-23 season)
- **Next step**: Phase 7 — deep research on what profitable NBA models use, then implement

## Key Decisions
- Using market odds as features is **valid** — it's public info, profitable on holdout = real signal
- Evaluate models with log loss + calibration (not ROI — ROI depends on betting strategy separately)
- All rolling features use `.shift(1)` — leakage prevention is critical
- Holdout = 2022-23 season, NEVER touch during development

## Candidate Directions for Phase 7
1. **Injury/lineup gap** — lines set 24-48h before tip, lineups 30 min before. Best real edge.
2. **Mise-o-jeu structural bias** — slow-moving Quebec book vs sharp books
3. **Line movement** — opening vs closing line, reverse line movement signal
4. **Opponent-specific matchup model** — team A strengths vs team B weaknesses

## Key Files
- `PLAN.md` — full experiment history and decisions
- `src/features/efficiency.py` — ORTG/DRTG/Four Factors feature builder (Phase 6)
- `src/models/train_efficiency.py` — Phase 6 training script
- `src/models/train.py` — main v4 model pipeline
- `src/data/loader.py` — data pipeline, rolling features, splits
- `data/dual_sided_2014_2025.csv` — box scores 2015-2026 (59 cols, 13457 games)
- `data/oddsData.csv` — moneyline odds 2007-2023 (primary training data)
