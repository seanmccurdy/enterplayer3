"""Full end-to-end V4b GSA-MoE Trainer (`distill_v4b` + `train_v4b_game`) & Antithetic ES (`train_es`).

`distill_v4b` is the exact cross-game training methodology that produced #1 Sol110C across 10 games:
1. Collect search-improved traces (`menu`, `ctx6`, `pi_search`, outcome `z`) via Fixed-Gumbel / PUCT.
2. Train ALL modules end-to-end with pure NumPy (no PyTorch/GPU):
   - Policy Head: KL(pi_search || P_net)
   - Distributional Critic: DreamerV3 symlog + 21-bin Two-Hot cross-entropy on TD(lambda) outcomes
   - Top-2 Sparse 4-Expert MoE + Router load-balancing
   - Permutation-invariant Action-Set Self-Attention
   - 16-unit GRU trained via 4-step Truncated BPTT + Auxiliary Next-Context Prediction
   - Anchor regularization toward pretrained flagship weights to preserve general game sense
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable
import numpy as np

from enterplayer3.arch.gsa_moe import (
    ATTN_DIM,
    CTX_DIM,
    GRU_DIM,
    NUM_EXPERTS,
    GSAMoEAgent,
    forward_gsa_moe_with_cache,
    gru_backward,
    gru_forward_with_cache,
    load_weights,
    softmax,
    symlog,
    two_hot_encode,
)
from enterplayer3.games.common import WIDTH, build_action_menu


def distill_v4b(
    episodes: list[dict],
    init_w: dict[str, np.ndarray] | None = None,
    preset: str = "flagship",
    use_attn: bool = True,
    use_symlog: bool = True,
    td_lambda: float = 0.97,
    bptt: bool = True,
    aux_w: float = 0.20,
    lr: float = 0.008,
    reg: float = 0.004,
    anchor_reg: float = 0.04,
    epochs: int = 12,
    seed: int = 110,
    out_path: str | Path | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
    """Full end-to-end V4b GSA-MoE backprop over collected search-improved episodes.

    Each episode dict must have:
      {"steps": [{"menu": (K,32), "ctx6": [6], "pi": (K,)}, ...], "z": float in [-1, 1]}
    """
    base = init_w if init_w is not None else load_weights(preset)
    w = {k: v.copy() for k, v in base.items()}
    rng = np.random.default_rng(seed)
    if not episodes:
        return w, {"pol_ce": 0.0, "val_ce": 0.0, "aux_mse": 0.0, "steps": 0, "episodes": 0}

    total_steps = sum(len(ep["steps"]) for ep in episodes)
    last_pce = last_vce = last_aux = 0.0

    for ep_i in range(epochs):
        order = rng.permutation(len(episodes))
        pce_sum = vce_sum = aux_sum = 0.0
        n_st = 0
        step_lr = lr * (0.94 ** ep_i)

        for idx in order:
            ep = episodes[int(idx)]
            z = float(ep["z"])
            steps = ep["steps"]
            T = len(steps)
            h = np.zeros(GRU_DIM, dtype=np.float64)
            g_hist, dh_window = [], []

            for t, st in enumerate(steps):
                menu = np.asarray(st["menu"], dtype=np.float64)
                ctx6 = np.asarray(st["ctx6"][:6], dtype=np.float64)
                pi_target = np.asarray(st["pi"], dtype=np.float64)
                v_scalar = z * (0.35 + 0.65 * (td_lambda ** (T - 1 - t)))
                v_tgt_sym = float(symlog(v_scalar)) if use_symlog else v_scalar
                two_hot = two_hot_encode(v_tgt_sym)

                h, gcache = gru_forward_with_cache(h, ctx6, w)
                pol_logits, _, _, v_probs, cache = forward_gsa_moe_with_cache(
                    menu, ctx6, h, w, use_attn=use_attn, use_symlog=use_symlog, sparse_top2=True,
                )
                probs = softmax(pol_logits, temp=1.0)
                pce_sum += -float(np.sum(pi_target * np.log(np.clip(probs, 1e-7, 1.0))))
                vce_sum += -float(np.sum(two_hot * np.log(np.clip(v_probs, 1e-7, 1.0))))
                n_st += 1

                d_aux = None
                if aux_w > 0.0 and t + 1 < T:
                    next_ctx = np.tanh(np.asarray(steps[t + 1]["ctx6"][:6], dtype=np.float64))
                    a_err = gcache["aux_pred"] - next_ctx
                    aux_sum += float(np.mean(a_err * a_err))
                    d_aux = (2.0 * aux_w / CTX_DIM) * a_err

                d_pol = 1.15 * (probs - pi_target)
                d_vdist = 0.85 * (v_probs - two_hot)

                a2_mix, pooled = cache["a2_mix"], cache["pooled"]
                d_pooled = w["w_vdist"] @ d_vdist
                da2_mix = np.outer(d_pol, w["w_pol"]) + (1.0 / max(1, menu.shape[0])) * d_pooled[None, :]

                for name_p, grad in (
                    ("w_pol", d_pol @ a2_mix),
                    ("w_lin", d_pol @ cache["m_in"]),
                    ("w_vdist", np.outer(pooled, d_vdist)),
                    ("b_vdist", d_vdist),
                ):
                    w[name_p] -= step_lr * np.clip(grad + reg * w[name_p] + anchor_reg * (w[name_p] - base[name_p]), -1.0, 1.0)

                # Top-2 Sparse MoE + Router backprop
                gates, active_e, g_norm = cache["gates"], cache["active_e"], cache["g_norm"]
                x_att = cache["x_att"]
                d_gates = np.zeros(NUM_EXPERTS, dtype=np.float64)
                dx_att = np.zeros_like(x_att)
                for e in active_e:
                    a1, t2, a2 = cache["exp_caches"][e]
                    ge = gates[e] / max(1e-6, g_norm)
                    d_gates[e] = float(np.sum(da2_mix * a2))
                    da2 = ge * da2_mix
                    dt2 = da2 * (1.0 - t2 * t2)
                    gw2 = a1.T @ dt2
                    gb2 = dt2.sum(axis=0)
                    da1 = dt2 @ w[f"ew2_{e}"].T + 0.5 * da2
                    dt1 = da1 * (1.0 - a1 * a1)
                    gw1 = x_att.T @ dt1
                    gb1 = dt1.sum(axis=0)
                    dx_att += dt1 @ w[f"ew1_{e}"].T
                    for name_p, grad in ((f"ew2_{e}", gw2), (f"eb2_{e}", gb2), (f"ew1_{e}", gw1), (f"eb1_{e}", gb1)):
                        w[name_p] -= step_lr * np.clip(grad + reg * w[name_p] + anchor_reg * (w[name_p] - base[name_p]), -1.0, 1.0)

                dg_logits = gates * (d_gates - float(np.sum(gates * d_gates))) + 0.02 * (gates - 1.0 / NUM_EXPERTS)
                w["gate_w"] -= step_lr * np.clip(np.outer(cache["gate_in"], dg_logits) + reg * w["gate_w"], -1.0, 1.0)
                w["gate_b"] -= step_lr * np.clip(dg_logits, -1.0, 1.0)

                # Action-Set Self-Attention backprop
                dxn = dx_att.copy()
                if use_attn and cache["A"] is not None:
                    att_ctx, A, Q, K, V, xn = cache["att_ctx"], cache["A"], cache["Q"], cache["K"], cache["V"], cache["xn"]
                    pre_o = att_ctx @ w["att_wo"]
                    d_pre_o = 0.35 * dx_att * (1.0 - np.tanh(pre_o) ** 2)
                    g_wo = att_ctx.T @ d_pre_o
                    d_att_ctx = d_pre_o @ w["att_wo"].T
                    g_wv = xn.T @ (A.T @ d_att_ctx)
                    dA = d_att_ctx @ V.T
                    dS = A * (dA - np.sum(A * dA, axis=1, keepdims=True)) / math.sqrt(ATTN_DIM)
                    g_wq = xn.T @ (dS @ K)
                    g_wk = xn.T @ (dS.T @ Q)
                    for name_p, grad in (("att_wo", g_wo), ("att_wv", g_wv), ("att_wq", g_wq), ("att_wk", g_wk)):
                        w[name_p] -= step_lr * np.clip(grad + reg * w[name_p] + anchor_reg * (w[name_p] - base[name_p]), -1.0, 1.0)

                # 4-step Truncated BPTT into GRU
                if bptt:
                    dh_step = dxn[:, WIDTH:].sum(axis=0) + (w["gate_w"][CTX_DIM:] @ dg_logits)
                    g_hist.append(gcache)
                    dh_window.append((dh_step, d_aux))
                    if len(g_hist) >= 4 or t == T - 1:
                        dh_carry = np.zeros(GRU_DIM, dtype=np.float64)
                        acc: dict[str, np.ndarray] = {}
                        for gc, (dhs, dax) in reversed(list(zip(g_hist, dh_window))):
                            dh_carry, ggrads = gru_backward(dh_carry + dhs, gc, w, d_aux=dax)
                            for gk, gv in ggrads.items():
                                acc[gk] = acc.get(gk, 0.0) + gv
                        for gk, gv in acc.items():
                            w[gk] -= (step_lr * 0.6) * np.clip(gv + reg * w[gk], -1.0, 1.0)
                        g_hist.clear()
                        dh_window.clear()

        last_pce = pce_sum / max(1, n_st)
        last_vce = vce_sum / max(1, n_st)
        last_aux = aux_sum / max(1, n_st)

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **w)

    return w, {
        "method": "v4b_end_to_end_bptt",
        "episodes": len(episodes),
        "steps": total_steps,
        "epochs": epochs,
        "pol_ce": round(last_pce, 4),
        "val_ce": round(last_vce, 4),
        "aux_mse": round(last_aux, 4),
        "saved_to": str(out_path) if out_path else None,
    }


def train_v4b_game(
    game: str,
    games: int = 8,
    epochs: int = 10,
    preset: str = "flagship",
    budget_ms: float = 10.0,
    out_path: str | Path | None = None,
    seed: int = 110,
) -> tuple[dict[str, np.ndarray], dict]:
    """Run the full Playlab V4b methodology (search trace collection + end-to-end distillation) on any bundled game."""
    from enterplayer3.adapters import make_gsa_bot
    from enterplayer3.agents import make_agent
    from enterplayer3.games import GAMES

    if game not in GAMES:
        raise ValueError(f"Unknown game '{game}'. Available: {sorted(GAMES)}")
    mod = GAMES[game]
    init_w = load_weights(preset)
    episodes: list[dict] = []

    for i in range(games):
        tr: list[dict] = []
        core = GSAMoEAgent(
            init_w,
            use_gumbel=(preset == "flagship"),
            use_attn=True,
            use_symlog=True,
            sparse_top2=True,
            gumbel_noise=0.30,
            seed=seed + i,
        )
        orig_choose = core.choose

        def recording_choose(root_bases, root_extras, root_ctx6, reply_fn=None, budget_ms=budget_ms, top_k=10):
            chosen, pi, val = orig_choose(root_bases, root_extras, root_ctx6, reply_fn=reply_fn, budget_ms=budget_ms, top_k=top_k)
            tr.append({"menu": build_action_menu(root_bases, root_extras, root_ctx6), "ctx6": root_ctx6, "pi": pi})
            return chosen, pi, val

        core.choose = recording_choose  # type: ignore[method-assign]
        bot_a = make_gsa_bot(core, game, budget_ms=budget_ms)
        bot_b = make_agent("baseline", game)
        res = mod.play_match(bot_a, bot_b, seed + i * 7, False)
        z = 2.0 * float(res["score"]) - 1.0
        if tr:
            episodes.append({"steps": tr, "z": z})

    return distill_v4b(episodes, init_w=init_w, epochs=epochs, seed=seed, out_path=out_path)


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
    """Antithetic Evolution Strategies for simulator-free / black-box games."""
    rng = np.random.default_rng(seed)
    w = {k: v.copy() for k, v in load_weights(preset).items()}
    if reset_head:
        w["w_pol"] = np.zeros_like(w["w_pol"])
        w["w_lin"] = np.zeros_like(w["w_lin"])
    best_fit = -1e9
    gen_means: list[float] = []
    opt_keys = ("w_pol", "w_lin", "gate_b")

    for gen in range(generations):
        g_seed = seed + gen * 101
        cur_sigma = sigma * (0.4 + 0.6 * (1.0 - gen / max(1, generations)))
        eps_list, diffs, fits = [], [], []
        for p_idx in range(pop_pairs):
            eps = {k: rng.normal(0.0, 1.0, size=w[k].shape) for k in opt_keys}
            w_pos, w_neg = dict(w), dict(w)
            for k in opt_keys:
                w_pos[k] = w[k] + cur_sigma * eps[k]
                w_neg[k] = w[k] - cur_sigma * eps[k]
            f_pos = float(eval_weights_fn(w_pos, g_seed + p_idx))
            f_neg = float(eval_weights_fn(w_neg, g_seed + p_idx))
            eps_list.append(eps)
            diffs.append(f_pos - f_neg)
            fits.extend([f_pos, f_neg])
            best_fit = max(best_fit, f_pos, f_neg)
        gen_means.append(float(np.mean(fits)))
        d_arr = np.asarray(diffs, dtype=np.float64)
        std = float(d_arr.std())
        if std > 1e-6:
            d_norm = d_arr / std
            for k in opt_keys:
                grad = sum(float(d_norm[i]) * eps_list[i][k] for i in range(pop_pairs)) / (2.0 * pop_pairs)
                w[k] = w[k] + lr * grad

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **w)

    return w, {
        "method": "antithetic_es",
        "generations": generations,
        "episodes": generations * pop_pairs * 2,
        "early_fitness": round(float(np.mean(gen_means[: max(1, generations // 4)])), 3),
        "late_fitness": round(float(np.mean(gen_means[-max(1, generations // 4) :])), 3),
        "best_fitness": round(float(best_fit), 3),
        "saved_to": str(out_path) if out_path else None,
    }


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
