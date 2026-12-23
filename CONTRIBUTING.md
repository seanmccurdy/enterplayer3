# Contributing to EnterPlayer3

We welcome new game adapters, stronger objective benchmarks, bug fixes, and documentation improvements.

## Core Rule

**Never add game-specific branches to `src/enterplayer3/arch/gsa_moe.py`.**
All game-specific observation encoding, legal-move enumeration, and shallow lookahead belong in an adapter module.

## Adding a New Game Adapter

1. Scaffold a template:
   ```bash
   p3 onboard your_game
   ```
2. Implement `bases`, `extras` (12 features), `ctx6` (6 context scalars), and `reply_fn(idx, sim_i) -> float` in `[-1, 1]`.
3. Add a deterministic smoke test in `tests/test_smoke.py`.
4. Run `pytest -q` and ensure all tests pass cleanly on CPU.
5. Open a pull request with paired match results (`gsa-moe` vs. `random` and vs. a built-in heuristic) and measured `p95_a_ms`.
