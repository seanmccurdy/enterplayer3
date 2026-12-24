<div align="center">

# EnterPlayer3

### Drop a lightweight unified AI into any game.

*One game-agnostic neural-search brain (`V4b GSA-MoE`), local CLI (`p3`), zero-dependency MCP server, and Agent Skill — CPU-only, `<90 ms` p95, zero game-specific logic in the core.*

[![Release](https://img.shields.io/github/v/release/seanmccurdy/enterplayer3?style=flat-square&color=f97316)](https://github.com/seanmccurdy/enterplayer3/releases)
[![CPU-Friendly](https://img.shields.io/badge/inference-CPU--only%20%3C100ms-8b5cf6?style=flat-square)](#curated-shipped-roster)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab?style=flat-square)](pyproject.toml)
[![MCP Ready](https://img.shields.io/badge/MCP-stdio%20server-10b981?style=flat-square)](#agent-skill--mcp)
[![Stars](https://img.shields.io/github/stars/seanmccurdy/enterplayer3?style=flat-square)](https://github.com/seanmccurdy/enterplayer3/stargazers)

[What It Does](#what-it-does) · [Getting Started](#getting-started) · [Agent Skill & MCP](#agent-skill--mcp) · [Showcases](#showcases) · [How It Can Be Used](#how-it-can-be-used) · [Benchmarks](#benchmarks--credibility-audit) · [Disclaimer](#disclaimer)

</div>

---

## What It Does

Most game-playing AIs are either **single-game specialists** (Stockfish, KataGo) or **heavyweight GPU research stacks**. **EnterPlayer3** takes a different approach:

- **One unchanged, lightweight architecture (`V4b GSA-MoE`)** plays radically different game genres — deterministic perfect-info, imperfect-info/bluffing, stochastic dice, multi-turn resource planning, simultaneous spatial grids, and pure cooperative games — using **zero game names or game-specific branches** in the core.
- **CPU-only, `<100 ms` p95**: Pure NumPy inference + optional 4.6 KB auto-compiling C++17 bitboard accelerator (with pure-Python fallback). No PyTorch, no GPU, no cloud API keys.
- **Built for both humans and AI coding agents**: Ships with a fast CLI (`enterplayer3` / `p3`), a zero-dependency stdio **MCP server** (`enterplayer3-mcp`), and a native **Agent Skill** ([`skills/enterplayer3/SKILL.md`](skills/enterplayer3/SKILL.md)) so Claude Code, Cursor, Antigravity, or Codex can onboard new games, run side-swapped paired matches, and audit objective strength locally.

### Architecture at a Glance (`src/enterplayer3/arch/gsa_moe.py`)

```text
Any Game Adapter (K legal moves × 32 features + 6 global context scalars)
        │
        ▼
  [1] 16-unit GRU History Encoder (Truncated BPTT)
  [2] DreamerV3 symlog(x) Scaling + RMSNorm
  [3] Permutation-Invariant Action-Set Self-Attention (K × K)
  [4] Top-2 Sparse 4-Expert MoE Trunk (eliminates cross-game interference)
  [5] Policy Residual Head + 21-Bin Two-Hot Distributional Critic (E[V], Var[V])
  [6] Q-Dominant Fixed-Gumbel Sequential Halving (or PUCT) under ms budget
```

---

## Getting Started

### 1. Install (One Command)

```bash
pip install git+https://github.com/seanmccurdy/enterplayer3.git
```

Or for local development:

```bash
git clone https://github.com/seanmccurdy/enterplayer3.git
cd enterplayer3
pip install -e ".[dev]"
pytest -q
```

### 2. Play & Benchmark Immediately

```bash
# See all 6 bundled multi-genre games and curated agents
p3 games
p3 agents

# Run a side-swapped paired match (Othello, Backgammon, Battlesnake, Splendor, Hanabi, Gwent)
p3 match othello gsa-moe baseline --pairs 4

# Run the objective Benchmark Credibility Audit (raw Hanabi /25 + C++17 D6 Othello Boss)
p3 audit --agents baseline gsa-moe gsa-moe-soup

# Scaffold a new adapter for YOUR game in ~30 lines
p3 onboard connect4

# Standard New-Game Workflow: Gen0 baseline -> offline search rollouts + hard-case replay -> distill_v4b -> gated champion.npz
p3 hillclimb battlesnake --rounds 2 --train-games 8 --eval-pairs 4

# Serve the promoted champion to JS/Three.js, Godot, Unity, or Rust games (<2 ms/call)
p3 serve --port 7337 --weights runs/battlesnake/champion.npz --live-learn
```

---

## Agent Skill & MCP

EnterPlayer3 is designed to plug directly into AI coding agents (Claude Code, Cursor, Antigravity, Codex).

### Quick Setup

```bash
p3 setup
```

### MCP Server Config

Add `enterplayer3-mcp` to your agent's MCP configuration:

```json
{
  "mcpServers": {
    "enterplayer3": {
      "command": "enterplayer3-mcp"
    }
  }
}
```

| MCP Tool | What It Returns |
|:---|:---|
| `list_games` | All bundled multi-genre games |
| `list_agents` | Curated V4b `GSA-MoE` agents & built-in baselines |
| `run_match` | Side-swapped W-D-L, score %, Elo delta, and `p95` latency (ms) |
| `run_benchmark_audit` | Objective raw Hanabi `/25` score + win rate vs. C++17 Depth-6 Othello Boss |
| `play_browser_game` | Drop `V4b GSA-MoE` into a live HTML5/Three.js browser game URL via Playwright (auto-detects `window.__enterplayer3__` hook or uses black-box canvas vision) |

### Bundled Agent Skill

Point your agent to [`skills/enterplayer3/SKILL.md`](skills/enterplayer3/SKILL.md) to give it the full game-onboarding, paired-evaluation, and benchmarking playbook.

---

## Showcases

### Showcase 1: Instant Paired Match (`gsa-moe` vs. `oth_alphabeta`)

```bash
$ p3 match othello gsa-moe baseline --pairs 2
```

```json
{
  "game": "othello",
  "agent_a": "gsa-moe",
  "agent_b": "baseline",
  "games": 4,
  "wins": 4,
  "draws": 0,
  "losses": 0,
  "score_pct": 100.0,
  "elo_delta": 798.3,
  "p95_a_ms": 20.88,
  "p95_b_ms": 88.63
}
```

### Showcase 2: Beating a C++17 Depth-6 Othello Boss (Objective Audit)

```bash
$ p3 audit --agents baseline gsa-moe gsa-moe-soup
```

- `baseline` (`oth_alphabeta`): **0.0%** vs. C++17 D6 Boss
- `gsa-moe` (single checkpoint): **41.7%** vs. C++17 D6 Boss
- `gsa-moe-soup` (2-way model soup): **54.2%** vs. C++17 D6 Boss *(outright winning score)*

### Showcase 3: Repo-Native 3v3 Real-Time Arena Adaptation (`0.0% → 43.8%` on CPU)

Instead of brittle browser screenshot scraping, plug EnterPlayer3 directly into **your own game repo's code** (Python directly, or JS/Three.js/Godot/Unity via `p3 serve` + [`examples/arena_3v3/js_client_example.js`](examples/arena_3v3/js_client_example.js)):

```bash
$ PYTHONPATH=src:. python examples/arena_3v3/train_and_prove.py
```

- **Zero-shot (before adaptation, zero hand-coded strategy rules)**: `0.0%` (`0–0–40`) vs. built-in 3v3 arena heuristic bots
- **After `train_es` (180 episodes, pure NumPy on CPU)**: **`43.8%` (`17–1–22`)** across 40 side-swapped full 3-slam matches at **`2.29 ms` p95 per tick**

### Showcase 4: Onboarding Any New Game in ~30 Lines

```bash
$ p3 onboard my_card_game
# -> writes adapter_my_card_game.py
```

Implement just 3 lightweight hooks (`bases`, `extras[12]`, `ctx6[6]`, and `reply_fn(idx, sim_i) -> float`) and your game immediately inherits GRU memory, Action-Set Self-Attention, Sparse MoE routing, and Q-Dominant Gumbel Sequential Halving. See [docs/ONBOARDING_GAMES.md](docs/ONBOARDING_GAMES.md).

---

## How It Can Be Used

1. **Drop-in AI Opponent for Indie & Homebrew Games**: Plug `gsa-moe` into any turn-based, card, tactics, or grid game with a single Python adapter — `<100 ms` per turn on CPU with compact, self-contained weights.
2. **Coding-Agent Playtesting & Hill-Climbing**: Connect `enterplayer3-mcp` + `skills/enterplayer3/SKILL.md` to Claude Code, Cursor, or Antigravity so your agent can build a game, generate an adapter, run paired matches, and verify win rates and latency automatically.
3. **Zero-Bloat Multi-Game Benchmark Harness**: Test your own search/RL bots against `gsa-moe`, `gsa-moe-soup`, and built-in heuristics across 6 distinct genres in seconds.
4. **Compact RL / Search Architecture Research**: Study how Gumbel Sequential Halving, Action-Set Self-Attention, DreamerV3 `symlog` distributional critics, and Sparse MoE interact without needing a GPU cluster.

---

## Curated Shipped Roster

| Agent | Architecture | 10-Game Mean Elo | Peak p95 | Role |
|:---|:---|---:|---:|:---|
| **`gsa-moe`** *(flagship)* | **V4b Fixed-Gumbel + Action-Set Attention + `symlog` Two-Hot + Top-2 MoE + BPTT GRU** | **1659.5** (`#1`) | **85.9 ms** | Default single-checkpoint generalist |
| **`gsa-moe-soup`** | **V4b 2-Way Model Soup + PUCT** | **1658.9** (`#2`) | 105.5 ms | Tactical/spatial specialist (`54.2%` vs. C++ D6 Boss) |
| **`baseline`** | Built-in per-game heuristics (`oth_alphabeta`, `hn_smartbot`, `bg_prime`, `bs_voronoi`, `sp_planner`, `Gw_Tempo`) | — | <25 ms | Zero-weight floor |
| **`random`** | Uniform random legal-move player | — | <1 ms | Sanity baseline |

---

## Benchmarks & Credibility Audit

Evaluated across a 110-round, 10-game cross-game campaign (59 full-coverage players across Chess, Go 9×9, Pokémon Showdown, HUNL Poker, Backgammon, Battlesnake, Splendor, Hanabi 2P, Othello 8×8, and 3-Round Battler):

| Agent | Hanabi 2P Raw Score (`/25`) | Hanabi Max | Othello vs. C++17 D6 Boss |
|:---|---:|---:|---:|
| `baseline` (`hn_smartbot` / `oth_alphabeta`) | 16.45 / 25 | 21 | 0.0% |
| V3 MoE (`Sol106A`, pre-V4 `#1`) | 16.80 / 25 | 21 | 8.3% |
| **`gsa-moe`** (`#1` Overall) | 16.35 / 25 | 21 | **41.7%** |
| **`gsa-moe-soup`** (`#2` Overall) | 16.15 / 25 | 21 | **54.2%** |

### Honest Remaining Limitations
- **Superhuman External Engines**: On Chess (`SF19 L20`, 2108) and Go 9×9 (`KataGo 8-visits`, 2620), a compact `<100 ms` CPU-only unified network remains `−267` and `−724` Elo behind specialized grandmaster engines (and `−57` Elo behind `Foul Play 100 ms` in Pokémon Showdown).
- **Hanabi Ceiling**: Reactive move scoring reaches `~16.4–16.95 / 25`; reaching `23–24 / 25` requires explicit public-belief-state / convention learning.
- **Real-Time Browser Vision (`p3 play-url`, Experimental)**: Best used with the 10-line `window.__enterplayer3__` SDK hook in your own web game repo (or `p3 serve` from JS/Three.js). Black-box CDP screenshot mode on heavy 3D WebGL sites runs at `~0.5–1 Hz` and is experimental — for real strength on your own game, wire EnterPlayer3 into your game's source code directly (see [`examples/arena_3v3/`](examples/arena_3v3/) and [docs/BROWSER_GAMES.md](docs/BROWSER_GAMES.md)).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/ABLATIONS.md](docs/ABLATIONS.md) for the full technical write-up.

---

## Disclaimer

EnterPlayer3 is an open-source research and development toolkit intended for **local AI experimentation, benchmarking, and game development**. It runs 100% locally with no telemetry or external network calls. Do not use EnterPlayer3 to gain unfair advantages on online multiplayer platforms or violate any third-party game's Terms of Service. See [SECURITY.md](SECURITY.md).

## Contributing & License

Contributions (especially new game adapters and objective benchmark bosses) are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).

Licensed under the [MIT License](LICENSE).
