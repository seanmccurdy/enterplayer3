---
name: enterplayer3
description: Onboard any game into EnterPlayer3's lightweight unified V4b GSA-MoE architecture, run side-swapped paired matches, audit objective strength against external bosses, and drive the local enterplayer3 MCP server.
---

# EnterPlayer3 — Agent Playbook

Use this skill whenever the user wants to plug a new game into **EnterPlayer3**, benchmark an AI player, or run paired evaluations locally.

## Core Principles

1. **Keep the core 100% game-agnostic**: Never add game names or game-specific branches inside `enterplayer3/arch/gsa_moe.py`. All domain logic belongs strictly in thin game adapters.
2. **Evidence over claims**: Always evaluate changes with side-swapped paired matches (`p3 match`) and, when applicable, objective external benchmarks (`p3 audit`).
3. **Latency budget**: Keep CPU inference under `<100 ms` p95 per move.

## Standard Workflow

### 1. Inspect Built-in Games & Agents
```bash
p3 games
p3 agents
```

### 2. Run a Paired Benchmark
```bash
p3 match othello gsa-moe baseline --pairs 6
p3 match battlesnake gsa-moe-soup baseline --pairs 6
```

### 3. Run the Objective Benchmark Credibility Audit
```bash
p3 audit --agents baseline gsa-moe gsa-moe-soup
```

### 4. Onboard Any New Game
```bash
p3 onboard my_game
```
Edit the generated `adapter_my_game.py` to implement:
- `bases`: fast 1-ply heuristic scores per legal action
- `extras`: 12 normalized domain features per legal action
- `ctx6`: 6 global game-state scalars (turn progress, score/resource diff, phase flags)
- `reply_fn(idx, sim_i) -> float`: shallow lookahead/rollout value in `[-1, 1]`

### 5. Plug Into Any User's Game Repo (JS/Three.js, Godot, Unity, Rust, Python) (`v0.3.0`)
1. Read the game's source code to identify state variables, legal actions, and win condition.
2. For Python games: wire an adapter (`p3 onboard my_game`) and adapt weights with `enterplayer3.trainer.train_es`.
3. For JS/Three.js, Godot, Unity, or C++ games: start `p3 serve --port 7337 --weights flagship` and call `POST http://127.0.0.1:7337/choose` directly from the game loop (see `examples/arena_3v3/js_client_example.js`).
4. Verify with paired full-match win rate and `p95` tick latency (see `examples/arena_3v3/train_and_prove.py`).

### 6. MCP Tools (when connected via `enterplayer3-mcp`)
- `list_games` — enumerate bundled games
- `list_agents` — enumerate curated agents & baselines
- `run_match` — run side-swapped paired matches with Elo delta and p95 latency
- `run_benchmark_audit` — measure raw Hanabi `/25` and win rate vs C++17 D6 Othello Boss
- `play_browser_game` — drive a live HTML5/Three.js browser game URL via Playwright (`window.__enterplayer3__` hook or black-box canvas vision)
