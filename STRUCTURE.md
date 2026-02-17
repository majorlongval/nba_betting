# NBA Betting Model: Project Structure

## Directory Layout

```
nba_betting/
├── core/                  # Core logic & reusable engines
│   ├── bet_logger.py      # Bet logging utility
│   ├── closer_logic.py    # Clutch stats (last 5 min) fetcher
│   ├── integrity_guardrail.py  # Model sanity checks
│   ├── kelly_engine.py    # Kelly Criterion staking math
│   └── orchestrator.py    # Top-level orchestration
│
├── features/              # Feature engineering
│   ├── add_b2b_feature.py      # Back-to-back flag
│   ├── build_b2b_features.py   # B2B fatigue flags (historical)
│   ├── build_bench_lookup.py   # Bench depth scoring
│   ├── build_gap_matrix.py     # Star gap matrix by season
│   ├── fetch_live_injuries.py  # Live star gap builder
│   ├── pace_calculator.py      # Pace feature utility
│   ├── parse_injuries.py       # Injury report parser
│   └── star_power_index.py     # Star fatigue index
│
├── training/              # Model training scripts
│   ├── build_deep_memory.py       # Dual-sided dataset builder
│   ├── build_signal_nn.py         # Signal orchestrator NN
│   ├── build_signal_nn_v2.py      # Signal NN V2 (leak-proof)
│   ├── build_spread_nn.py         # Spread sniper NN
│   ├── nba_meta_orchestrator.py   # Meta-stacking model
│   ├── train_mov_engine.py        # Margin of Victory engine
│   └── validate_brain.py          # Holdout validation
│
├── prediction/            # Daily betting & scanning
│   ├── hybrid_engine.py          # Relative edge engine
│   ├── parlay_optimizer.py       # Parlay correlation audit
│   ├── predict_calibrated.py     # V18 calibrated predictions
│   ├── slate_scan_v2.py          # War Room scanner V3
│   ├── war_room_master.py        # War Room with Kelly sizing
│   └── war_room_v17_scan.py      # V17 ML scan
│
├── data_pipeline/         # Data fetching & merging
│   ├── build_pro_data.py         # Raw -> dual-sided dataset
│   ├── fetch_bench_stats.py      # Bench/starter box scores
│   ├── fetch_bench_stats_v3.py   # V3 batch fetcher
│   ├── fetch_data.py             # NBA game history (2015-2024)
│   ├── fetch_todays_slate.py     # Today's game slate
│   ├── injury_engine_pilot.py    # Star gap data fetch
│   └── merge_odds.py             # Stats + odds merger
│
├── agents/                # Specialized betting agents
│   ├── agent_bench.py
│   ├── agent_blowout.py
│   ├── agent_lookahead.py
│   └── agent_pace.py
│
├── services/              # Sport-specific API wrappers
│   ├── nba_service.py
│   └── mlb_service.py
│
├── data/                  # Datasets (not in git)
├── models/                # Trained .pkl models (not in git)
├── plots/                 # Generated visualizations
├── logs/                  # Runtime logs
├── audit_logs/            # Holdout validation scripts
├── experiments/           # Experiment logs & sub-experiments
├── archive/               # Historical/retired scripts
├── history_dump/          # Betting history records
└── THE_VAULT_LOCKED/      # Locked audit data
```

## Key Docs

- `ARCHITECTURE.md` - System architecture overview (agents -> brain -> output)
- `MODELS.md` - Model registry (champion vs experimental)
- `MODEL_ENGINE_ROADMAP.md` - Feature engineering roadmap
- `LEAKAGE_PREVENTION.md` - Data leakage prevention protocol
- `SIGNAL_COMBINER.md` - Signal combination strategy
- `WAR_ROOM_REPORT.md` - Latest war room analysis
