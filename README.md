# EnterPlayer3 — Drop a 122 KB Unified AI Into Any Game (V4b `GSA-MoE` + CLI + MCP)

**A local, CPU-only, game-agnostic AI agent lab, CLI, and MCP server for onboarding, playing, and honestly benchmarking agents across diverse game genres.**

Inspired by [`morluto/rea`](https://github.com/morluto/rea)'s local CLI + MCP ergonomics for coding agents, **Playlab** gives both humans and AI agents a zero-bloat local harness to:
1. Run one **single, unchanged game-agnostic neural-search architecture (`V4b GSA-MoE`, ~122 KB weights, <90 ms p95 on CPU)** across radically different game genres.
2. Scaffold new game adapters in ~30 lines (`p3 onboard my_game`).
3. Run paired matches and **objective external strength audits** (raw Hanabi `/25` + C++17 Depth-6 Othello Boss) locally over CLI or MCP.

---

## Quickstart

```bash
pip install -e .

# List bundled multi-genre games & curated agents
p3 games
p3 agents

# Run a side-swapped paired match (Othello, Backgammon, Battlesnake, Splendor, Hanabi, Gwent)
p3 match othello gsa-moe baseline --pairs 4

# Run the Benchmark Credibility Audit (raw Hanabi /25 + C++17 D6 Othello Boss)
p3 audit --agents baseline gsa-moe gsa-moe-soup

# Scaffold a new game adapter for V4b GSA-MoE
p3 onboard connect4
```

### MCP Server Integration (Claude Code, Cursor, Antigravity, Codex)

Expose `list_games`, `list_agents`, `run_match`, and `run_benchmark_audit` directly to any coding agent over stdio MCP:

```json
{
  "mcpServers": {
    "enterplayer3": {
      "command": "enterplayer3-mcp"
    }
  }
}
```

---

## Curated Shipped Roster

Rather than shipping dozens of experimental checkpoints, EnterPlayer3 ships a minimal, purposeful roster (total model weight footprint: **245 KB**):

| Agent | Weights | Architecture | 10-Game Mean Elo | Peak p95 | Role |
|:---|---:|:---|---:|---:|:---|
| **`gsa-moe`** *(default)* | 122 KB | **V4b Fixed-Gumbel + Action-Set Attention + `symlog` Two-Hot Critic + Top-2 Sparse MoE + BPTT GRU** (`Sol110C`) | **1659.5** (`#1`) | **85.9 ms** | Single-checkpoint flagship across all 10 games |
| **`gsa-moe-soup`** | 123 KB | **V4b 2-Way Model Soup + PUCT** (`Sol110D`) | **1658.9** (`#2`) | 105.5 ms | Tactical/spatial specialist; beats C++17 D6 Othello Boss (`54.2%`) |
| **`baseline`** | 0 KB | Game-specific built-in heuristics (`oth_alphabeta`, `hn_smartbot`, `bg_prime`, `bs_voronoi`, `sp_planner`, `Gw_Tempo`) | — | <25 ms | Zero-weight benchmark floor |
| **`random`** | 0 KB | Uniform legal-move baseline | — | <1 ms | Sanity check |

---

## 10-Game Research Results & Benchmark Credibility Audit

In the full 10-game Playlab campaign (59 full-coverage players across Chess, Go 9×9, Pokémon Showdown, HUNL Poker, Backgammon, Battlesnake, Splendor, Hanabi 2P, Othello 8×8, and 3-Round Battler), **V4b swept `#1`–`#5` Overall** (+52.8 Elo above V3 MoE):

### Objective Strength Audit (Independent of Internal Elo)

| Agent | Hanabi 2P Raw Score (`/25`) | Hanabi Max | Othello Win Rate vs. C++17 Depth-6 Boss |
|:---|---:|---:|---:|
| `baseline` (`hn_smartbot` / `oth_alphabeta`) | 16.45 / 25 | 21 | 0.0% |
| V3 MoE (`Sol106A`, pre-V4 `#1`) | 16.80 / 25 | 21 | 8.3% |
| **`gsa-moe`** (`Sol110C`, `#1` Overall) | 16.35 / 25 | 21 | **41.7%** |
| **`gsa-moe-soup`** (`Sol110D`, `#2` Overall) | 16.15 / 25 | 21 | **54.2%** |

### Honest Remaining Limits
- **External Superhuman Engines**: In Chess (`SF19 L20`, 2108) and Go (`KataGo 8-visits`, 2620), a compact `<100 ms` CPU-only unified network remains `−267` and `−724` Elo behind specialized grandmaster engines (and `−57` Elo behind `Foul Play 100 ms` in Pokémon).
- **Hanabi Ceiling**: Reactive scoring reaches `~16.4–16.95 / 25`; reaching `23–24 / 25` requires explicit public-belief-state / convention learning.
- **Discrete-Action Focus**: Bundled games are turn-based/simultaneous strategy, card, imperfect-info, and grid games; real-time pixel/Gymnasium adapters are not bundled in `v0.1`.

---

## Documentation

- [Architecture Deep Dive (`V4b GSA-MoE`)](docs/ARCHITECTURE.md)
- [Scientific Ablations (`V1 → V4b` & Gumbel Post-Mortem)](docs/ABLATIONS.md)
- [Onboarding a New Game](docs/ONBOARDING_GAMES.md)

## License

MIT — see [LICENSE](LICENSE).
