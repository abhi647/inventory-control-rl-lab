# Inventory Control RL Lab

![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-PPO-orange.svg)
![SimPy](https://img.shields.io/badge/SimPy-simulation-lightgrey.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

A compact reinforcement-learning sandbox for **inventory control**.

This repository simulates a simple **factory -> warehouse -> market** supply chain using **SimPy**, wraps it as a **Gymnasium** environment, trains a **PPO** agent with **Stable-Baselines3**, and includes both a **live simulation UI** and an **academic-style comparison figure**.

![Inventory control loop](docs/inventory-control-loop.svg)

## Why this repo exists

Most supply-chain demos talk about AI in vague terms. This repo is intentionally smaller and clearer.

It focuses on one practical question:

> given current inventory and current demand, how much should the system replenish now, knowing that the consequences show up later?

That makes the project useful as a teaching tool for:

- sequential decision-making
- reinforcement learning for replenishment
- state, action, delay, and reward design
- comparing learned policies with fixed heuristics

## What is in the environment

The environment models three moving parts:

- `Factory`: upstream supply
- `Warehouse`: customer-facing inventory buffer
- `Market`: demand generator and revenue sink/source

The agent observes:

- factory inventory
- warehouse inventory
- current market demand

The agent acts by choosing:

- one replenishment quantity from `0` to `100`

The reward function encourages:

- higher revenue
- lower warehouse holding cost
- lower unmet demand
- fewer invalid orders

## Repository layout

```text
inventory-control-rl-lab/
├── README.md
├── LICENSE
├── requirements.txt
├── train_agent.py
├── test_env.py
├── evaluate_agent.py
├── inventory_control_environment/
│   ├── __init__.py
│   ├── simulation_nodes.py
│   └── supply_chain_env.py
├── trained_models/
│   └── ppo_inventory_control_agent.zip
├── visualization/
│   ├── build_dashboard.py
│   ├── build_academic_figure.py
│   ├── live_simulation.html
│   └── live_simulation_server.py
└── docs/
    ├── inventory-control-loop.svg
    └── academic-policy-comparison.png
```

## Quickstart

### 1. Create an environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the smoke test

```bash
python test_env.py
```

This checks that the Gymnasium environment is valid and runs a short random rollout.

### 3. Train the policy

```bash
python train_agent.py
```

The script trains PPO and saves the model to:

```text
trained_models/ppo_inventory_control_agent.zip
```

### 4. Evaluate against a fixed baseline

```bash
python evaluate_agent.py
```

The baseline always orders `30` units. The evaluation script compares average reward over multiple episodes.

## Live simulation UI

This repo includes a raw live UI backed by the real Python environment.

```bash
MPLCONFIGDIR=.cache/matplotlib \
XDG_CACHE_HOME=.cache \
python visualization/live_simulation_server.py --port 8780 --seed 7 --steps 40
```

Then open:

```text
http://127.0.0.1:8780/live_simulation.html
```

The UI supports:

- `trained` policy mode
- `baseline` policy mode
- `manual` order control
- step-by-step execution
- continuous run mode
- live inventory and reward charts

## Academic-style analysis output

To generate a clean comparison figure plus CSV traces:

```bash
python visualization/build_academic_figure.py --seed 7 --steps 40
```

This produces:

- a PNG figure
- an SVG figure
- trained and baseline trace CSV files
- a summary CSV

Example figure:

![Academic policy comparison](docs/academic-policy-comparison.png)

## Technical notes

- The environment is intentionally small. It is a **didactic lab**, not a production optimization system.
- The repo includes a trained model so the live simulation works immediately.
- The package directory still uses the original `inventory_control_environment` name to avoid breaking the verified runtime path.
- Demand is synthetic and the network structure is single-echelon, so the right interpretation is **replenishment control demo**, not “real supply-chain solution”.

## What to improve next

- replace random demand with reusable scenario libraries
- add variable lead times and disruptions
- benchmark against reorder-point and base-stock heuristics
- model multiple SKUs or multiple warehouses
- track fill rate and service level more explicitly inside the environment

## License

MIT
