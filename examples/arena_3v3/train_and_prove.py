"""End-to-end repo-native proof: adapt EnterPlayer3 V4b GSA-MoE to the 3v3 real-time arena and prove win rate."""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np

from enterplayer3.arch.gsa_moe import load_weights
from enterplayer3.trainer import make_recording_agent, train_es
from examples.arena_3v3.game import extract_features, heuristic_policy, play_full_match


def evaluate_vs_heuristic(weights: dict[str, np.ndarray], pairs: int = 20, seed_base: int = 5000) -> dict:
    wins = draws = losses = 0
    lat_ms: list[float] = []
    for i in range(pairs):
        for swap in (False, True):
            agents = {hid: make_recording_agent(weights, trace=None, noise=0.0, seed=seed_base + i * 10 + hid) for hid in range(6)}

            def gsa_pol(st, hid):
                t0 = time.perf_counter()
                b, ex, c6 = extract_features(st, hid)
                act = agents[hid](b, ex, c6)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                return act

            seed = seed_base + i * 2 + (1 if swap else 0)
            if not swap:
                sc = play_full_match(gsa_pol, heuristic_policy, seed=seed)["score"]
            else:
                sc = 1.0 - play_full_match(heuristic_policy, gsa_pol, seed=seed)["score"]

            if sc > 0.51:
                wins += 1
            elif sc < 0.49:
                losses += 1
            else:
                draws += 1
    n = pairs * 2
    return {
        "games": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate_pct": round(100.0 * (wins + 0.5 * draws) / n, 1),
        "p95_tick_ms": round(float(np.percentile(lat_ms, 95)), 3) if lat_ms else None,
    }


def main() -> None:
    base_w = load_weights("flagship")
    before = evaluate_vs_heuristic(base_w, pairs=20, seed_base=5000)

    def eval_candidate(w: dict[str, np.ndarray], eval_seed: int) -> float:
        # Evaluate candidate across 2 seeds (smooth fitness: slam margin + win bonus)
        total = 0.0
        for s_off in (0, 1):
            agents = {hid: make_recording_agent(w, noise=0.0, seed=eval_seed + s_off * 10 + hid) for hid in range(3)}

            def gsa_pol(st, hid):
                b, ex, c6 = extract_features(st, hid)
                return agents[hid](b, ex, c6)

            res = play_full_match(gsa_pol, heuristic_policy, seed=eval_seed + s_off)
            slam_diff = (res["slams"][0] - res["slams"][1]) / 3.0
            total += res["score"] + 0.5 * slam_diff
        return total / 2.0

    t0 = time.perf_counter()
    adapted_w, train_stats = train_es(
        eval_candidate,
        generations=18,
        pop_pairs=5,
        sigma=0.35,
        lr=0.35,
        preset="flagship",
        reset_head=True,
        seed=200,
        out_path=Path("examples/arena_3v3/arena3v3_adapted.npz"),
    )
    train_s = round(time.perf_counter() - t0, 2)
    after = evaluate_vs_heuristic(adapted_w, pairs=20, seed_base=5000)

    report = {
        "game": "arena_3v3 (real-time 3v3 moon-slam, zero hand-coded base priors)",
        "train_seconds": train_s,
        "train_stats": train_stats,
        "before_zero_shot": before,
        "after_adaptation": after,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
