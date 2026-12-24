# Changelog

## [v0.2.0] — 2026-12-23

### Added
- **Model-Free Reactive Mode (`reply_fn=None`)** in `src/enterplayer3/arch/gsa_moe.py`: runs GRU + Action-Set Self-Attention + Top-2 Sparse MoE policy directly in `<1 ms` for live real-time games without a cloneable forward simulator.
- **Pure-NumPy Visual Frame Encoder (`src/enterplayer3/vision.py`)**: downsamples `<canvas>` / PNG frames to `16×16` RGB, extracts motion energy and salient target centroids, and scores 12 universal real-time macro-actions (`WASD` + mouse aim + `LMB`/`Q`/`Space`/`E`) with zero PyTorch/Pillow dependencies.
- **Playwright Browser Bridge (`src/enterplayer3/browser_bridge.py`)**: `p3 play-url <url>` CLI command and `play_browser_game` MCP tool supporting both black-box `<canvas>` vision and an optional 10-line `window.__enterplayer3__` game-dev SDK hook.
- **Browser Games Guide (`docs/BROWSER_GAMES.md`)** and updated test coverage for reactive vision mode and MCP tools.

## [v0.1.0] — 2026-12-23

### Added
- **Unified V4b `GSA-MoE` Core** (`src/enterplayer3/arch/gsa_moe.py`): Single game-agnostic architecture combining Q-Dominant Fixed-Gumbel Sequential Halving, Permutation-Invariant Action-Set Self-Attention, DreamerV3 `symlog` + 21-bin Two-Hot Distributional Critic, Top-2 Sparse 4-Expert MoE, and 16-unit BPTT GRU.
- **Curated 245 KB Shipped Roster**:
  - `gsa-moe` (`122 KB`, `#1` Overall across 10 games at `1659.5` mean Elo, `85.9 ms` peak p95)
  - `gsa-moe-soup` (`123 KB`, `#2` Overall at `1658.9` mean Elo, `54.2%` vs. C++17 Depth-6 Othello Boss)
  - Built-in `baseline` heuristics and `random` players
- **6 Self-Contained Multi-Genre Games**: Othello 8×8 (with auto-compiling C++17 bitboard accelerator + Python fallback), Backgammon, Battlesnake, Splendor, Hanabi 2P, and 3-Round Battler (Gwent-like).
- **CLI (`enterplayer3` / `p3`)**: `games`, `agents`, `match`, `audit`, `onboard`, `setup`, and `mcp`.
- **Zero-Dependency Stdio MCP Server (`enterplayer3-mcp`)** & **Agent Skill (`skills/enterplayer3/SKILL.md`)** for Claude Code, Cursor, Antigravity, and Codex.
- **GitHub Actions CI** across Linux & macOS (Python 3.10–3.12).
