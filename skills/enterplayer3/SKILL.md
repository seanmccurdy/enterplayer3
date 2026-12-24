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

## Standard New-Game Workflow (Mandatory Default)

Never jump straight to showing an untrained Episode-0 agent live. For **every** new game, follow the 4-stage `p3 hillclimb` loop first:

1. **Read the game's source code & scaffold an adapter** (`p3 onboard my_game`): expose `bases`, `extras[12]`, `ctx6[6]`, optional `entities[M][8]`, and a shallow forward `reply_fn` / trajectory lookahead.
2. **Play Headless First + Hill-Climb (`p3 hillclimb` / `hillclimb_custom`)**:
   - **Gen 0 Baseline**: Measure initial performance on a fixed held-out suite and record failure seeds.
   - **Offline Search Rollouts + Hard-Case Oversampling**: Run search rollouts (`pi_search`, `z`), oversampling the exact seeds/opponents where the current champion failed (exploiter principle).
   - **End-to-End `distill_v4b` + Checkpoint Gating**: Train all modules (BPTT GRU, Action-Set Attention, Sparse MoE, DreamerV3 `symlog` Two-Hot Critic) and promote `Gen r -> champion.npz` **only** if it beats the previous champion on the fixed held-out suite.
3. **Deploy the Promoted Champion (`p3 serve --weights runs/<game>/champion.npz`)**: Present the trained expert alongside its `hillclimb_report.json` (`Gen 0 -> Gen R` progression). Optional `--live-learn` can polish weights further during live play.

```bash
# Example on a bundled game:
p3 hillclimb battlesnake --rounds 2 --train-games 8 --eval-pairs 4
p3 serve --port 7337 --weights runs/battlesnake/champion.npz
```

### 6. MCP Tools (when connected via `enterplayer3-mcp`)
- `list_games` — enumerate bundled games
- `list_agents` — enumerate curated agents & baselines
- `run_match` — run side-swapped paired matches with Elo delta and p95 latency
- `run_benchmark_audit` — measure raw Hanabi `/25` and win rate vs C++17 D6 Othello Boss
- `play_browser_game` — drive a live HTML5/Three.js browser game URL via Playwright (`window.__enterplayer3__` hook or black-box canvas vision)
