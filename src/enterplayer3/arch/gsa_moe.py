"""V4b GSA-MoE: Single Modular Game-Agnostic Architecture (CPU-only, <100 ms p95, compact weights).

Zero game names or game-specific branches anywhere in this module:
- Module 1: 16-unit GRU History Encoder (trained via Truncated BPTT + aux next-context prediction).
- Module 2: Permutation-invariant Action-Set Self-Attention across all K legal moves.
- Module 3: Top-2 Sparse 4-Expert Soft-Routed MoE Trunk (eliminates cross-game interference).
- Module 4: DreamerV3 symlog(x) + 21-Bin Two-Hot Distributional Critic + Policy Residual Head.
- Module 5: Q-Dominant Fixed-Gumbel Sequential Halving (or PUCT) under a uniform millisecond budget.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable
import numpy as np

from enterplayer3.games.common import WIDTH, build_action_menu

GRU_DIM = 16
CTX_DIM = 6
NUM_EXPERTS = 4
EXP_HIDDEN = 48
ATTN_DIM = 24
NUM_BINS = 21
BIN_CENTERS = np.linspace(-1.5, 1.5, NUM_BINS, dtype=np.float64)
WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    s = (logits - float(np.max(logits))) / max(1e-4, temp)
    e = np.exp(np.clip(s, -30.0, 0.0))
    return e / float(e.sum())


def symlog(x: np.ndarray | float) -> np.ndarray | float:
    return np.sign(x) * np.log1p(np.abs(x))


def symexp(x: np.ndarray | float) -> np.ndarray | float:
    return np.sign(x) * np.expm1(np.abs(x))


def two_hot_encode(y: float) -> np.ndarray:
    """DreamerV3 two-hot encoding of scalar symlog target `y` onto `BIN_CENTERS`."""
    yc = float(np.clip(y, BIN_CENTERS[0], BIN_CENTERS[-1]))
    hi = int(np.searchsorted(BIN_CENTERS, yc, side="right"))
    hi = min(max(hi, 1), NUM_BINS - 1)
    lo = hi - 1
    w_hi = (yc - BIN_CENTERS[lo]) / max(1e-8, BIN_CENTERS[hi] - BIN_CENTERS[lo])
    out = np.zeros(NUM_BINS, dtype=np.float64)
    out[lo] = 1.0 - w_hi
    out[hi] = w_hi
    return out


def gru_forward_with_cache(h_prev: np.ndarray, ctx6: np.ndarray, w: dict[str, np.ndarray]) -> tuple[np.ndarray, dict]:
    xh = np.concatenate([ctx6, h_prev])
    z = _sigmoid(xh @ w["gru_wz"] + w["gru_bz"])
    r = _sigmoid(xh @ w["gru_wr"] + w["gru_br"])
    xr = np.concatenate([ctx6, r * h_prev])
    h_tilde = np.tanh(xr @ w["gru_wh"] + w["gru_bh"])
    h_next = (1.0 - z) * h_prev + z * h_tilde
    aux_pred = np.tanh(h_next @ w["aux_w"] + w["aux_b"])
    return h_next, {
        "h_prev": h_prev, "ctx6": ctx6, "xh": xh, "xr": xr,
        "z": z, "r": r, "h_tilde": h_tilde, "h_next": h_next, "aux_pred": aux_pred,
    }


def gru_backward(dh_next: np.ndarray, gcache: dict, w: dict[str, np.ndarray], d_aux: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Exact single-step GRU backprop for Truncated BPTT."""
    grads: dict[str, np.ndarray] = {}
    dh = dh_next.copy()
    if d_aux is not None:
        aux_p = gcache["aux_pred"]
        d_pre = d_aux * (1.0 - aux_p * aux_p)
        grads["aux_w"] = np.outer(gcache["h_next"], d_pre)
        grads["aux_b"] = d_pre
        dh = dh + w["aux_w"] @ d_pre
    z, r, h_prev, h_tilde = gcache["z"], gcache["r"], gcache["h_prev"], gcache["h_tilde"]
    dz = dh * (h_tilde - h_prev) * z * (1.0 - z)
    dh_tilde = dh * z * (1.0 - h_tilde * h_tilde)
    dxr = dh_tilde @ w["gru_wh"].T
    dr = dxr[CTX_DIM:] * h_prev * r * (1.0 - r)
    dxh = dz @ w["gru_wz"].T + dr @ w["gru_wr"].T
    grads["gru_wz"] = np.outer(gcache["xh"], dz)
    grads["gru_bz"] = dz
    grads["gru_wr"] = np.outer(gcache["xh"], dr)
    grads["gru_br"] = dr
    grads["gru_wh"] = np.outer(gcache["xr"], dh_tilde)
    grads["gru_bh"] = dh_tilde
    dh_prev = dh * (1.0 - z) + dxh[CTX_DIM:] + dxr[CTX_DIM:] * r
    return dh_prev, grads


def gru_forward(h_prev: np.ndarray, ctx6: np.ndarray, w: dict[str, np.ndarray]) -> np.ndarray:
    h_next, _ = gru_forward_with_cache(h_prev, ctx6, w)
    return h_next


def init_weights(seed: int = 110) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    in_dim = WIDTH + GRU_DIM
    w = {
        "gru_wz": rng.normal(0.0, 0.12, (CTX_DIM + GRU_DIM, GRU_DIM)),
        "gru_bz": np.full(GRU_DIM, -0.4, dtype=np.float64),
        "gru_wr": rng.normal(0.0, 0.12, (CTX_DIM + GRU_DIM, GRU_DIM)),
        "gru_br": np.zeros(GRU_DIM, dtype=np.float64),
        "gru_wh": rng.normal(0.0, 0.12, (CTX_DIM + GRU_DIM, GRU_DIM)),
        "gru_bh": np.zeros(GRU_DIM, dtype=np.float64),
        "aux_w": rng.normal(0.0, 0.08, (GRU_DIM, CTX_DIM)),
        "aux_b": np.zeros(CTX_DIM, dtype=np.float64),
        "att_wq": rng.normal(0.0, 0.08, (in_dim, ATTN_DIM)),
        "att_wk": rng.normal(0.0, 0.08, (in_dim, ATTN_DIM)),
        "att_wv": rng.normal(0.0, 0.08, (in_dim, ATTN_DIM)),
        "att_wo": rng.normal(0.0, 0.06, (ATTN_DIM, in_dim)),
        "gate_w": rng.normal(0.0, 0.12, (CTX_DIM + GRU_DIM, NUM_EXPERTS)),
        "gate_b": np.zeros(NUM_EXPERTS, dtype=np.float64),
        "w_lin": np.zeros(WIDTH, dtype=np.float64),
        "w_pol": np.zeros(EXP_HIDDEN, dtype=np.float64),
        "w_vdist": np.zeros((EXP_HIDDEN, NUM_BINS), dtype=np.float64),
        "b_vdist": np.zeros(NUM_BINS, dtype=np.float64),
    }
    for e in range(NUM_EXPERTS):
        w[f"ew1_{e}"] = rng.normal(0.0, 0.08, (in_dim, EXP_HIDDEN))
        w[f"eb1_{e}"] = np.zeros(EXP_HIDDEN, dtype=np.float64)
        w[f"ew2_{e}"] = rng.normal(0.0, 0.08, (EXP_HIDDEN, EXP_HIDDEN))
        w[f"eb2_{e}"] = np.zeros(EXP_HIDDEN, dtype=np.float64)
    return w


def load_weights(preset: str = "flagship") -> dict[str, np.ndarray]:
    """Load bundled pre-trained V4b GSA-MoE weights ('flagship' = Sol110C, 'soup' = Sol110D)."""
    fname = "gsa_moe_flagship.npz" if preset == "flagship" else "gsa_moe_soup.npz"
    path = WEIGHTS_DIR / fname
    with np.load(path) as data:
        return {k: np.asarray(data[k], dtype=np.float64) for k in data.files}


def forward_gsa_moe_with_cache(
    menu: np.ndarray,
    ctx6: np.ndarray,
    h: np.ndarray,
    w: dict[str, np.ndarray],
    use_attn: bool = True,
    use_symlog: bool = True,
    sparse_top2: bool = True,
):
    """Full forward pass returning (pol_logits, expected_val, val_std, v_probs, cache) for backprop."""
    k = menu.shape[0]
    m_in = symlog(menu) if use_symlog else menu
    h_rep = np.broadcast_to(h, (k, GRU_DIM))
    x0 = np.concatenate([m_in, h_rep], axis=1)
    rms = np.sqrt(np.mean(x0 * x0, axis=1, keepdims=True) + 1e-4)
    xn = x0 / np.maximum(1.0, rms)

    if use_attn and k > 1:
        q = xn @ w["att_wq"]
        kk = xn @ w["att_wk"]
        v = xn @ w["att_wv"]
        scores = (q @ kk.T) / math.sqrt(ATTN_DIM)
        scores -= scores.max(axis=1, keepdims=True)
        att = np.exp(np.clip(scores, -20.0, 0.0))
        att /= att.sum(axis=1, keepdims=True)
        att_ctx = att @ v
        x_att = xn + 0.35 * np.tanh(att_ctx @ w["att_wo"])
    else:
        q = kk = v = att = att_ctx = None
        x_att = xn

    gate_in = np.concatenate([symlog(ctx6) if use_symlog else ctx6, h])
    gates = softmax(gate_in @ w["gate_w"] + w["gate_b"], temp=1.0)
    active_e = tuple(int(i) for i in np.argsort(-gates)[:2]) if sparse_top2 else tuple(range(NUM_EXPERTS))
    g_norm = float(sum(gates[e] for e in active_e))

    a2_mix = np.zeros((k, EXP_HIDDEN), dtype=np.float64)
    exp_caches: list = [None] * NUM_EXPERTS
    for e in active_e:
        a1 = np.tanh(x_att @ w[f"ew1_{e}"] + w[f"eb1_{e}"])
        t2 = np.tanh(a1 @ w[f"ew2_{e}"] + w[f"eb2_{e}"])
        a2 = t2 + 0.5 * a1
        a2_mix += (gates[e] / max(1e-6, g_norm)) * a2
        exp_caches[e] = (a1, t2, a2)

    pol_logits = a2_mix @ w["w_pol"] + m_in @ w["w_lin"]
    pooled = 0.6 * a2_mix.max(axis=0) + 0.4 * a2_mix.mean(axis=0)
    v_probs = softmax(pooled @ w["w_vdist"] + w["b_vdist"], temp=1.0)
    ev_sym = float(np.dot(v_probs, BIN_CENTERS))
    var_sym = float(np.dot(v_probs, (BIN_CENTERS - ev_sym) ** 2))
    val = float(np.clip(symexp(ev_sym) if use_symlog else ev_sym, -1.0, 1.0))
    cache = {
        "m_in": m_in, "xn": xn, "x_att": x_att,
        "Q": q, "K": kk, "V": v, "A": att, "att_ctx": att_ctx,
        "gate_in": gate_in, "gates": gates, "active_e": active_e, "g_norm": g_norm,
        "exp_caches": exp_caches, "a2_mix": a2_mix, "pooled": pooled,
        "v_probs": v_probs, "val": val,
    }
    return pol_logits, val, math.sqrt(max(0.0, var_sym)), v_probs, cache


def forward_gsa_moe(
    menu: np.ndarray,
    ctx6: np.ndarray,
    h: np.ndarray,
    w: dict[str, np.ndarray],
    use_attn: bool = True,
    use_symlog: bool = True,
    sparse_top2: bool = True,
) -> tuple[np.ndarray, float, float]:
    """Forward pass returning (policy_residual[K], expected_value, value_std)."""
    pol_logits, val, val_std, _, _ = forward_gsa_moe_with_cache(
        menu, ctx6, h, w, use_attn=use_attn, use_symlog=use_symlog, sparse_top2=sparse_top2,
    )
    return pol_logits, val, val_std


class GSAMoEAgent:
    """V4b Q-Dominant GSA-MoE agent: verified search Q-values always lead final move selection."""

    def __init__(
        self,
        weights: dict[str, np.ndarray],
        use_gumbel: bool = True,
        use_attn: bool = True,
        use_symlog: bool = True,
        sparse_top2: bool = True,
        c_scale: float = 1.8,
        prior_w: float = 0.65,
        gumbel_noise: float = 0.0,
        seed: int = 110,
    ):
        self.w = weights
        self.use_gumbel = use_gumbel
        self.use_attn = use_attn
        self.use_symlog = use_symlog
        self.sparse_top2 = sparse_top2
        self.c_scale = c_scale
        self.prior_w = prior_w
        self.gumbel_noise = gumbel_noise
        self.rng = np.random.default_rng(seed)
        self.h = np.zeros(GRU_DIM, dtype=np.float64)

    def reset(self) -> None:
        self.h = np.zeros(GRU_DIM, dtype=np.float64)

    def choose(
        self,
        root_bases: list[float],
        root_extras: list[list[float]],
        root_ctx6: list[float],
        reply_fn: Callable[[int, int], float] | None = None,
        budget_ms: float = 16.0,
        top_k: int = 10,
    ) -> tuple[int, np.ndarray, float]:
        k = len(root_bases)
        if k <= 1:
            return 0, np.ones(1, dtype=np.float64), 0.0

        menu = build_action_menu(root_bases, root_extras, root_ctx6)
        bases_arr = np.asarray(root_bases, dtype=np.float64)
        ctx_arr = np.asarray(root_ctx6[:6], dtype=np.float64)
        self.h = gru_forward(self.h, ctx_arr, self.w)
        pol_res, root_v, _ = forward_gsa_moe(
            menu, ctx_arr, self.h, self.w,
            use_attn=self.use_attn, use_symlog=self.use_symlog, sparse_top2=self.sparse_top2,
        )
        priors = softmax(bases_arr + self.prior_w * pol_res, temp=1.0)
        log_priors = np.log(np.clip(priors, 1e-7, 1.0))

        # Model-free reactive mode for real-time / black-box games with no forward simulator (<1 ms!)
        if reply_fn is None:
            if self.gumbel_noise > 0.0:
                g = -np.log(-np.log(self.rng.uniform(1e-6, 1.0 - 1e-6, size=k))) * self.gumbel_noise
                chosen = int(np.argmax(log_priors + g))
            else:
                chosen = int(np.argmax(priors))
            return chosen, priors, float(root_v)

        N = np.zeros(k, dtype=np.float64)
        W = np.zeros(k, dtype=np.float64)
        deadline = time.perf_counter() + budget_ms / 1000.0

        if self.use_gumbel:
            g = (-np.log(-np.log(self.rng.uniform(1e-6, 1.0 - 1e-6, size=k))) * self.gumbel_noise) if self.gumbel_noise > 0.0 else np.zeros(k)
            active = list(int(i) for i in np.argsort(-(0.15 * log_priors + g))[: min(k, top_k)])
            for idx in active:
                N[idx] += 1.0
                W[idx] += float(reply_fn(idx, 0))
                if time.perf_counter() >= deadline:
                    break
            while len(active) > 1 and time.perf_counter() < deadline:
                scored = sorted(
                    active,
                    key=lambda i: -((W[i] / max(1.0, N[i])) + 0.08 * log_priors[i] + 0.15 * g[i]),
                )
                active = scored[: max(1, len(scored) // 2)]
                for idx in active:
                    if time.perf_counter() >= deadline:
                        break
                    N[idx] += 1.0
                    W[idx] += float(reply_fn(idx, int(N[idx] - 1)))
                if len(active) == 1:
                    break
            completed_q = np.array([W[i] / N[i] if N[i] > 0 else root_v for i in range(k)], dtype=np.float64)
            q_min, q_max = float(completed_q.min()), float(completed_q.max())
            q_norm = (completed_q - q_min) / max(0.10, q_max - q_min)
            pi = softmax(0.20 * log_priors + (self.c_scale * 2.5) * q_norm, temp=1.0)
            searched = [i for i in range(k) if N[i] > 0]
            chosen = max(searched, key=lambda i: (W[i] / N[i]) + 0.05 * log_priors[i]) if searched else int(np.argmax(pi))
            return chosen, pi, float(completed_q[chosen])

        order = list(int(i) for i in np.argsort(-priors)[: min(k, top_k)])
        total_sims = 0
        for idx in order:
            N[idx] += 1.0
            W[idx] += float(reply_fn(idx, 0))
            total_sims += 1
            if time.perf_counter() >= deadline:
                break
        while total_sims < min(28, len(order) * 3) and time.perf_counter() < deadline:
            sq = math.sqrt(total_sims + 1.0)
            best_a = max(order, key=lambda i: (W[i] / max(1.0, N[i])) + 1.4 * float(priors[i]) * sq / (1.0 + N[i]))
            N[best_a] += 1.0
            W[best_a] += float(reply_fn(best_a, int(N[best_a] - 1)))
            total_sims += 1
        q_scores = np.array([W[i] / N[i] if N[i] > 0 else root_v for i in range(k)], dtype=np.float64)
        pi = softmax(q_scores * 4.5 + 0.20 * log_priors, temp=1.0)
        searched = [i for i in order if N[i] > 0]
        chosen = max(searched, key=lambda i: q_scores[i] + 0.04 * log_priors[i]) if searched else order[0]
        return chosen, pi, float(q_scores[chosen])
