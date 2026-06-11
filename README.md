# Investigating mFRR Energy Activation Market Asymmetries

This repository contains the source code for the agent-based simulation framework developed as part of the master's thesis *An Agent-Based Model of Bidding Behavior and Balancing Price Formation in a Two-Stage Nordic Power Market* (NTNU, 2026, T. Å. Reite).

## What this is

A small two-stage power market simulator written in Python. Wind and hydro producer agents submit bidding curves to a day-ahead auction, then settle any deviations from the resulting schedule in a real-time balancing stage. Wind agents can be configured as fixed-strategy bidders, or trained with PPO reinforcement learning to discover their own strategies. Each simulation is fully specified by a YAML file under `simulation_yamls/`.

## This code will not run

The simulator depends on proprietary Nordic power-market data that is not included in this repository. As a result, the code cannot be executed as published — it is provided as a read-only reference accompanying the thesis.

## Layout

- `main.py` — entry point that runs all YAML configs sequentially.
- `utils/` — core simulation framework (markets, agents, RL, data plumbing).
- `tools/` — helper scripts (single-case run, replot, figure generation, etc.).
- `simulation_yamls/` — the ten case configurations used in the thesis.
- `thesis_diagrams/` — TikZ sources for the diagrams included in the thesis.
- `results_storage_structure.md` — notes on the layout of run outputs.

## Key dependencies

`torch`, `numpy`, `pandas`, `matplotlib`, `scipy`, `pyyaml`, `seaborn`, `volue_insight_timeseries`. Optional: `plotly` (for interactive 3D plots).

## License

MIT. See [`LICENSE`](LICENSE).

## Citing

If you use or refer to this work, please cite the master's thesis or its precursor article (forthcoming, 22nd International Conference on the European Energy Market, EEM 2026).
