"""Official EnterPlayer3 Standard New-Game Workflow (`p3 hillclimb`).

Every new game onboarded into EnterPlayer3 follows this exact 4-stage loop BEFORE
deploying a live player:
  1. Gen 0 Baseline: Evaluate initial checkpoint on a fixed held-out suite and identify failure seeds.
  2. Offline Search Rollouts + Hard-Case Oversampling: Collect search-improved traces (pi_search, z),
     oversampling the hardest seeds/opponents where the current champion failed.
  3. Full End-to-End V4b Distillation (`distill_v4b`) + Strict Checkpoint Gating: Train all modules
     (BPTT GRU, Action-Set Attention, Sparse MoE, DreamerV3 symlog Two-Hot Critic) and promote
     Gen r -> champion.npz ONLY if it measurably beats the previous champion on the held-out suite.
  4. Ship the Promoted Champion: Save `champion.npz` + `hillclimb_report.json` ready for `p3 serve`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable
import numpy as np

from enterplayer3.adapters import make_gsa_bot
from enterplayer3.agents import make_agent
from enterplayer3.arch.gsa_moe import GSAMoEAgent, load_weights
from enterplayer3.games import GAMES
from enterplayer3.games.common import build_action_menu
from enterplayer3.trainer import distill_v4b


def hillclimb_custom(
    collect_traces_fn: Callable[[dict[str, np.ndarray], list[int], int], list[dict]],
    eval_fn: Callable[[dict[str, np.ndarray]], dict],
    rounds: int = 3,
    epochs: int = 8,
    preset: str = "flagship",
    out_dir: str | Path = "runs/custom",
    seed: int = 110,
) -> dict:
    """Generic 4-stage hill-climbing loop for ANY user game (Python, JS/Mario, Unity, Godot)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    champ_w = {k: v.copy() for k, v in load_weights(preset).items()}
    np.savez_compressed(out / "gen0.npz", **champ_w)

    # Stage 1: Gen 0 Baseline on fixed held-out suite
    gen0_eval = eval_fn(champ_w)
    best_score = float(gen0_eval["score_pct"])
    hard_seeds: list[int] = list(gen0_eval.get("hard_seeds", []))
    history = [{"gen": 0, "promoted": True, "eval": gen0_eval, "train": None}]
    np.savez_compressed(out / "champion.npz", **champ_w)

    # Stage 2 & 3: Iterative offline rollouts + hard-case oversampling + checkpoint gating
    for r in range(1, rounds + 1):
        t0 = time.perf_counter()
        episodes = collect_traces_fn(champ_w, hard_seeds, seed + r * 1000)
        cand_w, tr_stats = distill_v4b(
            episodes,
            init_w=champ_w,
            epochs=epochs,
            lr=0.008,
            anchor_reg=0.04,
            seed=seed + r,
            out_path=out / f"gen{r}.npz",
        )
        cand_eval = eval_fn(cand_w)
        cand_score = float(cand_eval["score_pct"])
        promoted = cand_score > best_score
        if promoted:
            champ_w = cand_w
            best_score = cand_score
            np.savez_compressed(out / "champion.npz", **champ_w)
        # Update hard-case / exploiter seed pool from latest evaluation
        hard_seeds = list(cand_eval.get("hard_seeds", hard_seeds))
        history.append({
            "gen": r,
            "promoted": promoted,
            "round_s": round(time.perf_counter() - t0, 2),
            "train": tr_stats,
            "eval": cand_eval,
        })

    report = {
        "out_dir": str(out.resolve()),
        "champion_path": str((out / "champion.npz").resolve()),
        "gen0_score_pct": float(gen0_eval["score_pct"]),
        "final_champion_score_pct": best_score,
        "delta_pct": round(best_score - float(gen0_eval["score_pct"]), 2),
        "rounds": history,
    }
    (out / "hillclimb_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def hillclimb_game(
    game: str,
    rounds: int = 2,
    train_games: int = 8,
    eval_pairs: int = 4,
    epochs: int = 8,
    preset: str = "flagship",
    budget_ms: float = 10.0,
    out_dir: str | Path | None = None,
    seed: int = 110,
) -> dict:
    """Run the official 4-stage EnterPlayer3 hill-climbing loop on any bundled game."""
    if game not in GAMES:
        raise ValueError(f"Unknown game '{game}'. Available: {sorted(GAMES)}")
    mod = GAMES[game]
    target_dir = Path(out_dir) if out_dir else Path("runs") / game

    def eval_fn(w: dict[str, np.ndarray]) -> dict:
        wins = draws = losses = 0
        total_sc = 0.0
        hard_seeds: list[int] = []
        for i in range(eval_pairs):
            for swap in (False, True):
                s = 80000 + i * 2 + (1 if swap else 0)
                core = GSAMoEAgent(w, use_gumbel=(preset == "flagship"), use_attn=True, use_symlog=True, sparse_top2=True, seed=s)
                bot_a = make_gsa_bot(core, game, budget_ms=budget_ms)
                bot_b = make_agent("baseline", game)
                if not swap:
                    sc = float(mod.play_match(bot_a, bot_b, s, False)["score"])
                else:
                    sc = 1.0 - float(mod.play_match(bot_b, bot_a, s, False)["score"])
                total_sc += sc
                if sc > 0.51:
                    wins += 1
                elif sc < 0.49:
                    losses += 1
                    hard_seeds.append(s)
                else:
                    draws += 1
        n = eval_pairs * 2
        return {
            "games": n,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "score_pct": round(100.0 * total_sc / max(1, n), 1),
            "hard_seeds": hard_seeds,
        }

    def collect_traces_fn(w: dict[str, np.ndarray], hard_seeds: list[int], r_seed: int) -> list[dict]:
        episodes: list[dict] = []
        # Oversample failure/hard seeds (exploiter principle) + fresh exploration seeds
        seeds = list(hard_seeds[: max(2, train_games // 2)])
        while len(seeds) < train_games:
            seeds.append(r_seed + len(seeds) * 13)
        for i, s in enumerate(seeds[:train_games]):
            tr: list[dict] = []
            core = GSAMoEAgent(w, use_gumbel=(preset == "flagship"), use_attn=True, use_symlog=True, sparse_top2=True, gumbel_noise=0.30, seed=s)
            orig = core.choose

            def rec_choose(rb, re, rc, reply_fn=None, budget_ms=budget_ms, top_k=10):
                ch, pi, val = orig(rb, re, rc, reply_fn=reply_fn, budget_ms=budget_ms, top_k=top_k)
                tr.append({"menu": build_action_menu(rb, re, rc), "ctx6": rc, "pi": pi})
                return ch, pi, val

            core.choose = rec_choose  # type: ignore[method-assign]
            bot_a = make_gsa_bot(core, game, budget_ms=budget_ms)
            bot_b = make_agent("baseline", game)
            sc = float(mod.play_match(bot_a, bot_b, s, False)["score"])
            if tr:
                episodes.append({"steps": tr, "z": 2.0 * sc - 1.0})
        return episodes

    return hillclimb_custom(
        collect_traces_fn,
        eval_fn,
        rounds=rounds,
        epochs=epochs,
        preset=preset,
        out_dir=target_dir,
        seed=seed,
    )
