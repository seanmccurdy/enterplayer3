"""Curated agent registry: flagship `gsa-moe`, tactical `gsa-moe-soup`, and built-in game baselines."""
from __future__ import annotations

from typing import Callable

from enterplayer3.adapters import make_gsa_bot
from enterplayer3.arch.gsa_moe import GSAMoEAgent, load_weights
from enterplayer3.games import GAMES

AGENT_CATALOG = {
    "gsa-moe": {
        "kind": "unified_v4b",
        "source_id": "Sol110C",
        "description": "Flagship V4b GSA-MoE: Fixed-Gumbel Sequential Halving + Action-Set Attention + Symlog Distributional Critic + Top-2 Sparse MoE + BPTT GRU (122 KB, #1 Overall 1659.5, 85.9 ms peak p95).",
    },
    "gsa-moe-soup": {
        "kind": "unified_v4b",
        "source_id": "Sol110D",
        "description": "Tactical 2-Way Model Soup V4b GSA-MoE + PUCT (123 KB, #2 Overall 1658.9, #1 Go 1896, #1 Battlesnake 1715, 54.2% vs C++17 D6 Othello Boss).",
    },
    "baseline": {
        "kind": "heuristic",
        "source_id": "built-in",
        "description": "Strongest built-in game-specific heuristic baseline (oth_alphabeta, hn_smartbot, bg_prime, bs_voronoi, sp_planner, Gw_Tempo).",
    },
    "random": {
        "kind": "baseline",
        "source_id": "built-in",
        "description": "Uniform random legal-move baseline.",
    },
}

DEFAULT_HEURISTIC = {
    "othello": "oth_alphabeta",
    "backgammon": "bg_prime",
    "battlesnake": "bs_voronoi",
    "splendor": "sp_planner",
    "hanabi": "hn_smartbot",
    "gwent": "Gw_Tempo",
}

RANDOM_BOT = {
    "othello": "oth_random",
    "backgammon": "bg_random",
    "battlesnake": "bs_random",
    "splendor": "sp_random",
    "hanabi": "hn_random",
    "gwent": "Gw_Random",
}


def make_agent(name: str, game: str, budget_ms: float = 16.0) -> Callable:
    """Instantiate a playable bot callable for `(name, game)`."""
    if game not in GAMES:
        raise ValueError(f"Unknown game '{game}'. Available: {sorted(GAMES)}")
    if name == "gsa-moe":
        w = load_weights("flagship")
        core = GSAMoEAgent(w, use_gumbel=True, use_attn=True, use_symlog=True, sparse_top2=True, c_scale=1.8)
        return make_gsa_bot(core, game, budget_ms=budget_ms)
    if name == "gsa-moe-soup":
        w = load_weights("soup")
        core = GSAMoEAgent(w, use_gumbel=False, use_attn=True, use_symlog=True, sparse_top2=True, c_scale=1.6)
        return make_gsa_bot(core, game, budget_ms=budget_ms)
    mod = GAMES[game]
    if name == "baseline":
        return mod.make_bot(DEFAULT_HEURISTIC[game])
    if name == "random":
        return mod.make_bot(RANDOM_BOT[game])
    return mod.make_bot(name)
