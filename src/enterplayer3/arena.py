"""Paired match runner, latency telemetry, and Elo delta estimator."""
from __future__ import annotations

import math
import time
import numpy as np
from enterplayer3.agents import make_agent
from enterplayer3.games import GAMES


def _elo_delta(score: float) -> float:
    p = min(max(score, 0.01), 0.99)
    return round(400.0 * math.log10(p / (1.0 - p)), 1)


def _timed(fn, times: list[float]):
    def wrapped(*args, **kwargs):
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        times.append((time.perf_counter() - t0) * 1000.0)
        return out
    return wrapped


def run_paired_match(
    game: str,
    agent_a: str,
    agent_b: str,
    pairs: int = 6,
    seed: int = 1000,
    budget_ms: float = 16.0,
) -> dict:
    """Play `pairs` side-swapped games (2*pairs total) between `agent_a` and `agent_b`."""
    if game not in GAMES:
        raise ValueError(f"Unknown game '{game}'. Available: {sorted(GAMES)}")
    mod = GAMES[game]
    wins = draws = losses = 0
    total_score = 0.0
    lat_a: list[float] = []
    lat_b: list[float] = []

    for i in range(pairs):
        for swap in (False, True):
            bot_a = _timed(make_agent(agent_a, game, budget_ms=budget_ms), lat_a)
            bot_b = _timed(make_agent(agent_b, game, budget_ms=budget_ms), lat_b)
            g_seed = seed + i * 2 + (1 if swap else 0)
            if not swap:
                res = mod.play_match(bot_a, bot_b, g_seed, False)
                sc = float(res["score"])
            else:
                res = mod.play_match(bot_b, bot_a, g_seed, False)
                sc = 1.0 - float(res["score"])

            total_score += sc
            if sc > 0.51:
                wins += 1
            elif sc < 0.49:
                losses += 1
            else:
                draws += 1

    n_games = pairs * 2
    mean_score = total_score / max(1, n_games)
    return {
        "game": game,
        "agent_a": agent_a,
        "agent_b": agent_b,
        "games": n_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score_pct": round(100.0 * mean_score, 1),
        "elo_delta": _elo_delta(mean_score),
        "p95_a_ms": round(float(np.percentile(lat_a, 95)), 2) if lat_a else None,
        "p95_b_ms": round(float(np.percentile(lat_b, 95)), 2) if lat_b else None,
    }
