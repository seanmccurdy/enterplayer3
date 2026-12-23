# Onboarding a New Game

To connect any new discrete-action game to `V4b GSA-MoE`, run:

```bash
p3 onboard my_game
```

This generates `adapter_my_game.py` implementing three lightweight hooks:
1. **`bases` (`list[float]`) & `extras` (`list[list[float]]`)**: A fast 1-ply score and 12 normalized domain features for each legal move.
2. **`ctx6` (`list[float]`)**: 6 global state-context scalars (turn progress, resource differential, phase indicators) fed into the BPTT GRU and MoE router.
3. **`reply_fn(action_idx, sim_i) -> float`**: A fast shallow lookahead / rollout returning an estimated value in `[-1, 1]`.

No changes to `src/enterplayer3/arch/gsa_moe.py` are needed.
