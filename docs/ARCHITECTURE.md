# Architecture — V4b `GSA-MoE`

`src/enterplayer3/arch/gsa_moe.py` implements one unchanged, strictly game-agnostic core (zero game names or game-specific branches):

```
Legal Actions (K × 32 menu) + Context (6)
        │
        ▼
  [1] 16-unit GRU History Encoder (Truncated BPTT + Aux Next-Context)
        │
        ▼
  [2] DreamerV3 symlog(x) Scaling + RMSNorm
        │
        ▼
  [3] Permutation-Invariant Action-Set Self-Attention (K × K)
        │   (lets Action A attend to competing Action B)
        ▼
  [4] Top-2 Sparse 4-Expert MoE Trunk (48 hidden / expert)
        │   (eliminates cross-game gradient interference)
        ├──► Policy Residual Head  ──► Prior P(a)
        └──► 21-Bin Two-Hot Distributional Critic ──► E[V], Var[V]
        │
        ▼
  [5] Q-Dominant Fixed-Gumbel Sequential Halving (or PUCT)
        under uniform millisecond budget (<100 ms p95 on CPU)
```

## Key Design Lesson (R109 → R110)

In naive Gumbel Sequential Halving (`log_priors + c_vis * Q`), 1-ply `log_priors` can span 10× the dynamic range of bounded search values `Q ∈ [-1, 1]`, allowing static priors to override verified search refutations (which caused a −250 Elo regression in Othello).

V4b fixes this cleanly via **Q-dominant selection** (`Q + 0.08 * log_priors` during halving and `Q + 0.05 * log_priors` at final choice), preserving Gumbel's simulation efficiency while guaranteeing verified search values always win.
