# Scientific Ablations (`V1 → V4b`)

Summary of the 110-round cross-game hill-climbing campaign across 10 active games:

| Generation | Rounds | Core Architectural Change | Best 10-Game Mean Elo | Key Takeaway |
|:---|:---|:---|---:|:---|
| **V1 LeafNet** | R90–R100 | Shared 32-feature residual MLP + fixed search | ~1555 | Proved single feature contract transfers across Chess/Go/Pokémon/HUNL |
| **V2 ResMLP + GRU** | R101–R103 | 64-hidden ResMLP + 16-GRU + unified PUCT/Expectimax | ~1590 | Added history context and unified search across all 10 games |
| **V3 Sparse MoE** | R104–R108 | Truncated BPTT GRU + Task-Balanced Gradients + 4-Expert Top-2 MoE + Souping | 1606.7 (`Sol108D`) | Eliminated negative cross-game interference; beat `oth_alphabeta` |
| **V4 GSA-MoE** | R109 | + Action-Set Self-Attention + DreamerV3 `symlog` Two-Hot + naive Gumbel + C++17 Othello | 1607.5 (`Sol109B`) | Action-Set Attention worked immediately; naive Gumbel prior-override hurt Othello (−250 Elo) |
| **V4b GSA-MoE** | **R110** | **Q-Dominant Fixed-Gumbel (`Q + 0.08 * log_priors`) + C++17 D5–D6/D8 Othello** | **1659.5 (`Sol110C`)** | **Swept `#1`–`#5` Overall (+52.8 Elo); `Sol110D` beat C++17 D6 Othello Boss (`54.2%`)** |
