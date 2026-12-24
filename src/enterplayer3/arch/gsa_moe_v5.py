"""EnterPlayer3 V5 Unified Architecture (`GSA-MoE-V5`):
Extends V4b GSA-MoE with 3 strictly game-agnostic upgrades for 60 FPS real-time games
while staying 100% backward-compatible with V4b weights on turn-based strategy games:

1. Permutation-Invariant Entity / Spatial Cross-Attention (`entities: (M, 8)`):
   Attends from (ctx6, GRU h) over any variable-length set of nearby objects/tiles/enemies/teammates.
2. Action-Duration / Hold-Ticks Head (`HOLD_BUCKETS = (1, 2, 4, 8, 12)`):
   Predicts frame-exact action hold durations (e.g., short hop vs. full pit leap).
3. Per-Step GAE (`compute_gae`) using the existing DreamerV3 symlog distributional value head V(s_t).
"""
from __future__ import annotations

import math
import time
from typing import Callable
import numpy as np

from enterplayer3.arch.gsa_moe import (
    ATTN_DIM,
    BIN_CENTERS,
    CTX_DIM,
    EXP_HIDDEN,
    GRU_DIM,
    NUM_BINS,
    NUM_EXPERTS,
    GSAMoEAgent,
    forward_gsa_moe_with_cache,
    gru_forward_with_cache,
    load_weights,
    softmax,
    symexp,
    symlog,
)
from enterplayer3.games.common import WIDTH, build_action_menu

ENTITY_DIM = 8
HOLD_BUCKETS = (1, 2, 4, 8, 12)
NUM_HOLD = len(HOLD_BUCKETS)


def init_v5_weights(preset: str = "flagship", seed: int = 115) -> dict[str, np.ndarray]:
    """Load V4b flagship weights and attach zero-init residual V5 Entity + Duration heads."""
    w = {k: v.copy() for k, v in load_weights(preset).items()}
    rng = np.random.default_rng(seed)
    # Entity Cross-Attention (zero-init output projection -> exact V4b equivalence at step 0!)
    w["ent_wk"] = rng.normal(0.0, 0.08, (ENTITY_DIM, ATTN_DIM))
    w["ent_wv"] = rng.normal(0.0, 0.08, (ENTITY_DIM, ATTN_DIM))
    w["ent_wq"] = rng.normal(0.0, 0.08, (CTX_DIM + GRU_DIM, ATTN_DIM))
    w["ent_wo"] = np.zeros((ATTN_DIM, CTX_DIM), dtype=np.float64)
    # Action-Duration / Hold-Ticks head over MoE action embeddings
    w["w_hold"] = np.zeros((EXP_HIDDEN, NUM_HOLD), dtype=np.float64)
    w["b_hold"] = np.array([0.0, 0.2, 0.4, 0.2, 0.0], dtype=np.float64)
    return w


def attend_entities(entities: np.ndarray | None, ctx6: np.ndarray, h: np.ndarray, w: dict[str, np.ndarray]) -> np.ndarray:
    """Permutation-invariant cross-attention from (ctx6, h) into M entity/spatial tokens -> delta_ctx6."""
    if entities is None or len(entities) == 0:
        return np.zeros(CTX_DIM, dtype=np.float64)
    ent = symlog(np.asarray(entities, dtype=np.float64))
    if ent.ndim != 2 or ent.shape[1] < ENTITY_DIM:
        pad = np.zeros((ent.shape[0], ENTITY_DIM), dtype=np.float64)
        cols = min(ENTITY_DIM, ent.shape[1]) if ent.ndim == 2 else 0
        if cols > 0:
            pad[:, :cols] = ent[:, :cols]
        ent = pad
    else:
        ent = ent[:, :ENTITY_DIM]
    q = np.concatenate([symlog(ctx6), h]) @ w["ent_wq"]  # (ATTN_DIM,)
    K = ent @ w["ent_wk"]                                 # (M, ATTN_DIM)
    V = ent @ w["ent_wv"]                                 # (M, ATTN_DIM)
    sc = (K @ q) / math.sqrt(ATTN_DIM)
    att = softmax(sc, temp=1.0)
    pooled = att @ V                                      # (ATTN_DIM,)
    return 0.5 * np.tanh(pooled @ w["ent_wo"])            # (CTX_DIM,)


def compute_gae(
    rewards: list[float],
    values: list[float],
    dones: list[bool],
    gamma: float = 0.96,
    lam: float = 0.92,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-step Generalized Advantage Estimation (GAE) for 60 FPS long-horizon episodes."""
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float64)
    last_gae = 0.0
    for t in reversed(range(T)):
        next_v = 0.0 if (t == T - 1 or dones[t]) else float(values[t + 1])
        mask = 0.0 if dones[t] else 1.0
        delta = float(rewards[t]) + gamma * next_v * mask - float(values[t])
        last_gae = delta + gamma * lam * mask * last_gae
        adv[t] = last_gae
    returns = adv + np.asarray(values, dtype=np.float64)
    return adv, returns


class GSAMoEV5Agent:
    """V5 Unified Agent: Entity Cross-Attention + Action-Set Attention + Sparse MoE + Hold-Duration Head."""

    def __init__(self, weights: dict[str, np.ndarray] | None = None, gumbel_noise: float = 0.0, seed: int = 115):
        self.w = weights if weights is not None else init_v5_weights("flagship", seed=seed)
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
        entities: list[list[float]] | np.ndarray | None = None,
        reply_fn: Callable[[int, int], float] | None = None,
        budget_ms: float = 16.0,
        top_k: int = 10,
    ) -> dict:
        """Return {'action', 'hold_ticks', 'probs', 'value', 'val_std'}."""
        k = len(root_bases)
        ctx_raw = np.asarray(root_ctx6[:6], dtype=np.float64)
        ent_delta = attend_entities(entities, ctx_raw, self.h, self.w)
        ctx_fused = ctx_raw + ent_delta
        self.h, _ = gru_forward_with_cache(self.h, ctx_fused, self.w)

        menu = build_action_menu(root_bases, root_extras, ctx_fused.tolist())
        pol_res, root_v, val_std, _, cache = forward_gsa_moe_with_cache(
            menu, ctx_fused, self.h, self.w, use_attn=True, use_symlog=True, sparse_top2=True,
        )
        bases_arr = np.asarray(root_bases, dtype=np.float64)
        priors = softmax(bases_arr + 0.65 * pol_res, temp=1.0)
        log_priors = np.log(np.clip(priors, 1e-7, 1.0))

        if reply_fn is None or k <= 1:
            if self.gumbel_noise > 0.0 and k > 1:
                g = -np.log(-np.log(self.rng.uniform(1e-6, 1.0 - 1e-6, size=k))) * self.gumbel_noise
                chosen = int(np.argmax(log_priors + g))
            else:
                chosen = int(np.argmax(priors))
        else:
            # Delegate search directly to V4b Q-dominant Fixed-Gumbel logic
            sub = GSAMoEAgent(self.w, use_gumbel=True, use_attn=True, use_symlog=True, sparse_top2=True)
            sub.h = self.h.copy()
            chosen, priors, root_v = sub.choose(root_bases, root_extras, ctx_fused.tolist(), reply_fn, budget_ms=budget_ms, top_k=top_k)

        # Predict action hold duration (ticks) from chosen action's MoE embedding
        act_emb = cache["a2_mix"][chosen]
        hold_probs = softmax(act_emb @ self.w["w_hold"] + self.w["b_hold"], temp=1.0)
        hold_idx = int(np.argmax(hold_probs))
        return {
            "action": chosen,
            "hold_ticks": int(HOLD_BUCKETS[hold_idx]),
            "hold_idx": hold_idx,
            "probs": priors,
            "value": float(root_v),
            "val_std": float(val_std),
        }
