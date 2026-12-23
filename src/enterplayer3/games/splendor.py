"""Official 1v1 Splendor engine, economic engine-building ladder, and LeafNet adapter.

Rules (official 2-player Splendor):
- 5 gem colors (W, U, G, R, K) with 4 tokens each + 5 Gold wild tokens.
- 3 tiers of development cards (4 visible per tier), 3 Nobles (3 pts each).
- Actions: take 3 distinct gems, take 2 same gems (if >=4 in bank), buy visible/reserved card,
  or reserve a visible card (max 3 reserved, gains 1 gold if available). 10-gem hand cap.
- First player to >=15 prestige triggers final equal-turns round; highest prestige (tiebreak: fewest cards) wins.
"""
from __future__ import annotations

from itertools import combinations
import math
import random
import time
from typing import Callable

from enterplayer3.games.common import choose_with_leafnet, load_shared_head

ANCHORS = ("sp_random", "sp_greedy", "sp_engine", "sp_planner")

GUIDES = {
    "sp_random": "Uniform random legal 1v1 Splendor actions.",
    "sp_greedy": "Immediate prestige-point buyer that takes random gems toward highest-point cards.",
    "sp_engine": "Economic engine-builder prioritizing early Tier-1 gem discounts, Noble alignment, and gem tempo.",
    "sp_planner": "Multi-turn economic planner with target-card shortfall minimization, reserve-blocking, and endgame sprint.",
}

COLORS = 5  # 0..4 = W, U, G, R, K; 5 = Gold


def _generate_deck(rng: random.Random):
    """Generates balanced 3-tier Splendor card deck (40 T1, 30 T2, 20 T3) + 3 Nobles."""
    t1, t2, t3 = [], [], []
    cid = 0
    for bonus in range(5):
        # Tier 1: cheap discount engine cards (0 or 1 pt)
        for cost_pat, pts in (
            ([3, 0, 0, 0, 0], 0), ([2, 1, 0, 0, 0], 0), ([1, 1, 1, 0, 0], 0),
            ([1, 1, 1, 1, 0], 0), ([2, 1, 1, 0, 0], 0), ([2, 2, 0, 0, 0], 0),
            ([0, 0, 0, 4, 0], 1), ([2, 2, 1, 0, 0], 0),
        ):
            shift = (bonus + cid) % 5
            cost = [cost_pat[(i - shift) % 5] for i in range(5)]
            t1.append({"id": cid, "tier": 1, "bonus": bonus, "pts": pts, "cost": cost})
            cid += 1
        # Tier 2: mid-game 1-3 pts
        for cost_pat, pts in (
            ([3, 2, 2, 0, 0], 1), ([2, 3, 0, 0, 2], 1), ([5, 0, 0, 0, 0], 2),
            ([4, 2, 1, 0, 0], 2), ([5, 3, 0, 0, 0], 2), ([6, 0, 0, 0, 0], 3),
        ):
            shift = (bonus + cid) % 5
            cost = [cost_pat[(i - shift) % 5] for i in range(5)]
            t2.append({"id": cid, "tier": 2, "bonus": bonus, "pts": pts, "cost": cost})
            cid += 1
        # Tier 3: high-point finishers 3-5 pts
        for cost_pat, pts in (
            ([3, 3, 5, 3, 0], 3), ([7, 0, 0, 0, 0], 4),
            ([6, 3, 3, 0, 0], 4), ([7, 3, 0, 0, 0], 5),
        ):
            shift = (bonus + cid) % 5
            cost = [cost_pat[(i - shift) % 5] for i in range(5)]
            t3.append({"id": cid, "tier": 3, "bonus": bonus, "pts": pts, "cost": cost})
            cid += 1

    nobles = [
        {"pts": 3, "req": [4, 4, 0, 0, 0]},
        {"pts": 3, "req": [0, 4, 4, 0, 0]},
        {"pts": 3, "req": [0, 0, 4, 4, 0]},
        {"pts": 3, "req": [0, 0, 0, 4, 4]},
        {"pts": 3, "req": [4, 0, 0, 0, 4]},
        {"pts": 3, "req": [3, 3, 3, 0, 0]},
        {"pts": 3, "req": [0, 3, 3, 3, 0]},
        {"pts": 3, "req": [0, 0, 3, 3, 3]},
    ]
    rng.shuffle(t1)
    rng.shuffle(t2)
    rng.shuffle(t3)
    rng.shuffle(nobles)
    return [t1, t2, t3], nobles[:3]


def _can_buy(player: dict, card: dict) -> bool:
    deficit = 0
    for c in range(5):
        need = max(0, card["cost"][c] - player["bonuses"][c])
        if player["gems"][c] < need:
            deficit += need - player["gems"][c]
    return deficit <= player["gems"][5]


def _shortfall(player: dict, card: dict) -> int:
    deficit = 0
    for c in range(5):
        need = max(0, card["cost"][c] - player["bonuses"][c])
        deficit += max(0, need - player["gems"][c])
    return max(0, deficit - player["gems"][5])


def legal_actions(state: dict, p: int) -> list[tuple]:
    pl = state["players"][p]
    bank = state["bank"]
    acts = []

    # 1. Buy visible or reserved cards
    for t in range(3):
        for slot, card in enumerate(state["board"][t]):
            if card is not None and _can_buy(pl, card):
                acts.append(("buy", t, slot))
    for r_idx, card in enumerate(pl["reserved"]):
        if _can_buy(pl, card):
            acts.append(("buy_res", r_idx))

    # 2. Take 3 distinct gems (or 2/1 if bank low)
    avail = [c for c in range(5) if bank[c] > 0]
    if len(avail) >= 3:
        for comb in combinations(avail, 3):
            acts.append(("take3", comb))
    elif avail:
        acts.append(("take3", tuple(avail)))

    # 3. Take 2 same gems (if >=4 in bank)
    for c in range(5):
        if bank[c] >= 4:
            acts.append(("take2", c))

    # 4. Reserve visible card (limit to high-value / affordable soon to keep action menu sharp)
    if len(pl["reserved"]) < 3:
        for t in (2, 1, 0):
            for slot, card in enumerate(state["board"][t]):
                if card is not None and (card["pts"] >= 2 or t == 0):
                    acts.append(("reserve", t, slot))
                    if len(acts) >= 36:
                        break
            if len(acts) >= 36:
                break

    return acts or [("pass",)]


def _apply_action(state: dict, p: int, act: tuple) -> None:
    pl = state["players"][p]
    bank = state["bank"]
    kind = act[0]
    if kind == "buy":
        _, t, slot = act
        card = state["board"][t][slot]
        _pay_and_gain(pl, bank, card)
        state["board"][t][slot] = state["decks"][t].pop() if state["decks"][t] else None
    elif kind == "buy_res":
        card = pl["reserved"].pop(act[1])
        _pay_and_gain(pl, bank, card)
    elif kind == "take3":
        for c in act[1]:
            if bank[c] > 0:
                bank[c] -= 1
                pl["gems"][c] += 1
        _trim_gems(pl, bank)
    elif kind == "take2":
        c = act[1]
        bank[c] -= 2
        pl["gems"][c] += 2
        _trim_gems(pl, bank)
    elif kind == "reserve":
        _, t, slot = act
        card = state["board"][t][slot]
        pl["reserved"].append(card)
        state["board"][t][slot] = state["decks"][t].pop() if state["decks"][t] else None
        if bank[5] > 0:
            bank[5] -= 1
            pl["gems"][5] += 1
            _trim_gems(pl, bank)

    # Check Noble visit (at most 1 per turn)
    for i, nob in enumerate(state["nobles"]):
        if all(pl["bonuses"][c] >= nob["req"][c] for c in range(5)):
            pl["pts"] += nob["pts"]
            pl["nobles"] += 1
            state["nobles"].pop(i)
            break


def _pay_and_gain(pl: dict, bank: list[int], card: dict) -> None:
    gold_used = 0
    for c in range(5):
        need = max(0, card["cost"][c] - pl["bonuses"][c])
        paid = min(pl["gems"][c], need)
        pl["gems"][c] -= paid
        bank[c] += paid
        gold_used += need - paid
    pl["gems"][5] -= gold_used
    bank[5] += gold_used
    pl["bonuses"][card["bonus"]] += 1
    pl["pts"] += card["pts"]
    pl["cards"] += 1


def _trim_gems(pl: dict, bank: list[int]) -> None:
    while sum(pl["gems"]) > 10:
        # Return most abundant non-gold gem
        c = max(range(5), key=lambda i: pl["gems"][i])
        if pl["gems"][c] == 0:
            c = 5
        pl["gems"][c] -= 1
        bank[c] += 1


def _score_action(state: dict, p: int, act: tuple, mode: str) -> tuple[float, list[float]]:
    pl = state["players"][p]
    op = state["players"][1 - p]
    kind = act[0]
    noble_need = [sum(max(0, n["req"][c] - pl["bonuses"][c]) for n in state["nobles"]) for c in range(5)]
    vis_cards = [c for row in state["board"] for c in row if c is not None] + pl["reserved"]
    # Identify best target cards
    targets = sorted(vis_cards, key=lambda c: (_shortfall(pl, c) - 0.8 * c["pts"], -c["pts"]))[:3]
    target_need = [0] * 5
    for tc in targets:
        for c in range(5):
            target_need[c] += max(0, tc["cost"][c] - pl["bonuses"][c] - pl["gems"][c])

    pts_gain = 0.0
    bonus_val = 0.0
    shortfall_red = 0.0
    block_val = 0.0
    gems_gain = 0.0

    if kind in ("buy", "buy_res"):
        card = state["board"][act[1]][act[2]] if kind == "buy" else pl["reserved"][act[1]]
        pts_gain = float(card["pts"])
        b = card["bonus"]
        bonus_val = 1.0 + 0.45 * (1.0 if noble_need[b] > 0 else 0.0)
        if pl["pts"] + card["pts"] >= 15:
            pts_gain += 10.0
        if kind == "buy_res":
            pts_gain += 0.4
    elif kind == "take3":
        gems_gain = float(len(act[1]))
        shortfall_red = sum(min(2, target_need[c]) for c in act[1])
        # Penalize if already near 10 gems
        if sum(pl["gems"]) >= 9:
            gems_gain *= 0.3
    elif kind == "take2":
        c = act[1]
        gems_gain = 2.0
        shortfall_red = min(3, target_need[c]) * 1.1
        if sum(pl["gems"]) >= 9:
            gems_gain *= 0.3
    elif kind == "reserve":
        card = state["board"][act[1]][act[2]]
        # Valuable if opponent can nearly buy a high-point card or we want gold wild
        op_sf = _shortfall(op, card)
        block_val = (1.5 if op_sf <= 1 and card["pts"] >= 2 else 0.0) + (0.6 if state["bank"][5] > 0 else 0.0)
        shortfall_red = 0.5 if _shortfall(pl, card) <= 3 and card["pts"] >= 2 else -0.6

    endgame = max(pl["pts"], op["pts"]) / 15.0
    if mode == "greedy":
        score = 3.0 * pts_gain + 0.5 * bonus_val + 0.3 * gems_gain + 0.2 * shortfall_red
    elif mode == "engine":
        score = (1.8 + 1.8 * endgame) * pts_gain + (2.0 - 1.0 * endgame) * bonus_val + 0.7 * shortfall_red + 0.35 * gems_gain
    else:
        score = (
            (2.0 + 2.2 * endgame) * pts_gain
            + (2.1 - 1.1 * endgame) * bonus_val
            + 0.95 * shortfall_red
            + 0.9 * block_val
            + 0.35 * gems_gain
        )

    feat12 = [
        math.tanh(pts_gain / 4.0),
        math.tanh(bonus_val / 2.0),
        math.tanh(shortfall_red / 4.0),
        math.tanh(block_val / 2.0),
        gems_gain / 3.0,
        1.0 if kind in ("buy", "buy_res") else 0.0,
        1.0 if kind == "reserve" else 0.0,
        pl["pts"] / 15.0,
        op["pts"] / 15.0,
        sum(pl["bonuses"]) / 12.0,
        sum(pl["gems"]) / 10.0,
        endgame,
    ]
    return score, feat12


def make_bot(name: str) -> Callable:
    head = load_shared_head(name, "splendor") if name not in GUIDES else None

    def act(obs: dict) -> int:
        state, p, acts = obs["state"], obs["player"], obs["actions"]
        if len(acts) == 1:
            return 0
        if name == "sp_random":
            return random.Random(obs["seed"]).randrange(len(acts))
        mode = "greedy" if name == "sp_greedy" else ("engine" if name == "sp_engine" else "planner")
        bases, extras = [], []
        for a in acts:
            sc, f12 = _score_action(state, p, a, mode)
            bases.append(sc)
            extras.append(f12)

        if head is not None:
            pl, op = state["players"][p], state["players"][1 - p]
            ctx6 = [
                (pl["pts"] - op["pts"]) / 10.0,
                max(pl["pts"], op["pts"]) / 15.0,
                (sum(pl["bonuses"]) - sum(op["bonuses"])) / 8.0,
                sum(pl["gems"]) / 10.0,
                len(pl["reserved"]) / 3.0,
                len(state["nobles"]) / 3.0,
            ]
            return choose_with_leafnet(bases, extras, ctx6, head)
        return max(range(len(bases)), key=lambda i: bases[i])

    return act


def play_match(bot0, bot1, seed: int, record_frames: bool = True) -> dict:
    rng = random.Random(seed)
    decks, nobles = _generate_deck(rng)
    board = [[decks[t].pop() for _ in range(4)] for t in range(3)]
    state = {
        "bank": [4, 4, 4, 4, 4, 5],
        "decks": decks,
        "board": board,
        "nobles": nobles,
        "players": [
            {"gems": [0] * 6, "bonuses": [0] * 5, "pts": 0, "cards": 0, "nobles": 0, "reserved": []},
            {"gems": [0] * 6, "bonuses": [0] * 5, "pts": 0, "cards": 0, "nobles": 0, "reserved": []},
        ],
    }
    times = [[], []]
    frames = []
    final_round = False
    for turn in range(1, 90):
        for p in (0, 1):
            acts = legal_actions(state, p)
            bot = bot0 if p == 0 else bot1
            t0 = time.perf_counter()
            idx = int(bot({"state": state, "player": p, "actions": acts, "turn": turn, "seed": seed * 151 + turn * 2 + p}))
            times[p].append((time.perf_counter() - t0) * 1000.0)
            if not (0 <= idx < len(acts)):
                idx = 0
            _apply_action(state, p, acts[idx])
            if state["players"][p]["pts"] >= 15:
                final_round = True
            if record_frames:
                frames.append({
                    "turn": turn, "player": p, "action": str(acts[idx][0]),
                    "pts": [state["players"][0]["pts"], state["players"][1]["pts"]],
                    "bonuses": [state["players"][0]["bonuses"][:], state["players"][1]["bonuses"][:]],
                    "gems": [state["players"][0]["gems"][:], state["players"][1]["gems"][:]],
                    "bank": state["bank"][:],
                })
        if final_round:
            break

    p0, p1 = state["players"][0], state["players"][1]
    if p0["pts"] != p1["pts"]:
        score = 1.0 if p0["pts"] > p1["pts"] else 0.0
    elif p0["cards"] != p1["cards"]:
        score = 1.0 if p0["cards"] < p1["cards"] else 0.0
    else:
        score = 0.5
    return {
        "score": score,
        "pts": [p0["pts"], p1["pts"]],
        "reason": f"pts:{p0['pts']}-{p1['pts']}",
        "times": times,
        "frames": frames,
    }
