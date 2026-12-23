"""Benchmark Credibility Audit: objective external strength tests beyond internal Elo."""
from __future__ import annotations

from enterplayer3.adapters import board_to_bb, get_othello_native
from enterplayer3.agents import make_agent
from enterplayer3.games import hanabi, othello


def make_othello_d6_boss():
    """C++17 Depth-6 (Depth-8 exact endgame) Othello alpha-beta boss."""
    native = get_othello_native()
    if native is None:
        return othello.make_bot("oth_alphabeta")

    def act(obs: dict) -> int:
        board, color, moves = obs["board"], obs["color"], obs["moves"]
        if len(moves) == 1:
            return 0
        me_bb, op_bb = board_to_bb(board, color)
        d = 8 if board.count(0) <= 12 else 6
        best_i, best_v = 0, -1e9
        for i, (sq, _) in enumerate(moves):
            v = float(native.othello_search_child(me_bb, op_bb, sq, d))
            if v > best_v:
                best_v = v
                best_i = i
        return best_i

    return act


def run_benchmark_audit(
    agents: list[str] | None = None,
    n_hanabi: int = 10,
    n_othello_pairs: int = 6,
) -> dict[str, dict]:
    """Audit agents on raw Hanabi 2P score (/25) and head-to-head vs C++17 Depth-6 Othello Boss."""
    targets = agents or ["baseline", "gsa-moe", "gsa-moe-soup"]
    partner = hanabi.make_bot("hn_conventions")
    boss = make_othello_d6_boss()
    boss_name = "C++17 D6 Othello Boss" if get_othello_native() is not None else "Python oth_alphabeta"
    out: dict[str, dict] = {}
    for name in targets:
        h_scores = []
        for s in range(n_hanabi):
            bot = make_agent(name, "hanabi")
            sc, _, _ = hanabi._play_coop_game(bot, partner, 990000 + s, False)
            h_scores.append(sc)
        o_pts = []
        for s in range(n_othello_pairs):
            bot = make_agent(name, "othello")
            r0 = othello.play_match(bot, boss, 991000 + s * 2, False)["score"]
            r1 = 1.0 - othello.play_match(boss, bot, 991000 + s * 2 + 1, False)["score"]
            o_pts.append(0.5 * (r0 + r1))
        out[name] = {
            "hanabi_raw_mean_25": round(sum(h_scores) / max(1, len(h_scores)), 2),
            "hanabi_max_25": max(h_scores) if h_scores else 0,
            "othello_boss": boss_name,
            "othello_vs_boss_pct": round(100.0 * sum(o_pts) / max(1, len(o_pts)), 1),
        }
    return out
