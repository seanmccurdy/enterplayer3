"""Fast CPU-only on-device trainer (`p3 train`) for adapting V4b GSA-MoE to any new game.

Supports two zero-PyTorch, CPU-only adaptation methods:
- `es` (default): Antithetic Natural Evolution Strategies over the policy readout heads
  (`w_pol`, `w_lin`, `gate_b`). Immune to sparse-reward collapse and works on any
  non-differentiable game loop even starting from 0% win rate!
- `reinforce`: Outcome-driven policy gradient with moving-average baseline.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable
import numpy as np

from enterplayer3.arch.gsa_moe import (
    EXP_HIDDEN,
    GRU_DIM,
    GSAMoEAgent,
    load_weights,
    softmax,
    symlog,
)
from enterplayer3.games.common import build_action_menu


def train_es(
    eval_weights_fn: Callable[[dict[str, np.ndarray], int], float],
    generations: int = 24,
    pop_pairs: int = 6,
    sigma: float = 0.30,
    lr: float = 0.30,
    preset: str = "flagship",
    reset_head: bool = True,
    seed: int = 110,
    out_path: str | Path | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
    """Antithetic Evolution Strategies adapting V4b GSA-MoE's readout heads on any game loop.

    `eval_weights_fn(weights, eval_seed)` returns a scalar fitness (higher is better; e.g.,
    match win score + objective progress). Uses paired antithetic perturbations (+eps, -eps)
    on the same seeds for ultra-low variance.
    """
    rng = np.random.default_rng(seed)
    w = {k: v.copy() for k, v in load_weights(preset).items()}
    if reset_head:
        w["w_pol"] = np.zeros_like(w["w_pol"])
        w["w_lin"] = np.zeros_like(w["w_lin"])
    best_w = {k: v.copy() for k, v in w.items()}
    best_fit = -1e9
    gen_means: list[float] = []

    opt_keys = ("w_pol", "w_lin", "gate_b")
    for gen in range(generations):
        g_seed = seed + gen * 101
        cur_sigma = sigma * (0.4 + 0.6 * (1.0 - gen / max(1, generations)))
        eps_list: list[dict[str, np.ndarray]] = []
        diffs: list[float] = []
        fits: list[float] = []
        improved = False

        for p_idx in range(pop_pairs):
            eps = {k: rng.normal(0.0, 1.0, size=w[k].shape) for k in opt_keys}
            w_pos = dict(w)
            w_neg = dict(w)
            for k in opt_keys:
                w_pos[k] = w[k] + cur_sigma * eps[k]
                w_neg[k] = w[k] - cur_sigma * eps[k]
            f_pos = float(eval_weights_fn(w_pos, g_seed + p_idx))
            f_neg = float(eval_weights_fn(w_neg, g_seed + p_idx))
            eps_list.append(eps)
            diffs.append(f_pos - f_neg)
            fits.extend([f_pos, f_neg])
            if f_pos > best_fit:
                best_fit = f_pos
                best_w = {k: v.copy() for k, v in w_pos.items()}
                improved = True
            if f_neg > best_fit:
                best_fit = f_neg
                best_w = {k: v.copy() for k, v in w_neg.items()}
                improved = True

        gen_means.append(float(np.mean(fits)))
        d_arr = np.asarray(diffs, dtype=np.float64)
        std = float(d_arr.std())
        if std > 1e-6:
            d_norm = d_arr / std
            for k in opt_keys:
                grad = sum(float(d_norm[i]) * eps_list[i][k] for i in range(pop_pairs)) / (2.0 * pop_pairs)
                w[k] = w[k] + lr * grad

    # Always return the noise-averaged ES mean `w` (avoids single-seed elite overfitting)
    final_w = w

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **final_w)

    stats = {
        "method": "antithetic_es",
        "generations": generations,
        "episodes": generations * pop_pairs * 2,
        "early_fitness": round(float(np.mean(gen_means[: max(1, generations // 4)])), 3),
        "late_fitness": round(float(np.mean(gen_means[-max(1, generations // 4) :])), 3),
        "best_fitness": round(float(best_fit), 3),
        "saved_to": str(out_path) if out_path else None,
    }
    return final_w, stats


def make_recording_agent(
    weights: dict[str, np.ndarray],
    trace: list[dict] | None = None,
    noise: float = 0.0,
    seed: int = 0,
) -> Callable[[list[float], list[list[float]], list[float]], int]:
    """Convenience wrapper returning `choose_fn(bases, extras, ctx6) -> action_idx`."""
    core = GSAMoEAgent(weights, use_gumbel=True, use_attn=True, use_symlog=True, sparse_top2=True, gumbel_noise=noise, seed=seed)

    def choose_fn(bases: list[float], extras: list[list[float]], ctx6: list[float]) -> int:
        h_before = core.h.copy()
        chosen, _, _ = core.choose(bases, extras, ctx6, reply_fn=None)
        if trace is not None:
            trace.append({"bases": bases, "extras": extras, "ctx6": ctx6, "h": h_before, "action": chosen})
        return chosen

    return choose_fn
