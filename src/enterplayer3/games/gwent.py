"""3-Round Resource-Pacing Card Battler (Gwent-style Best-of-3) + ladder + LeafNet adapter.

Rules:
- Each player starts with a symmetric 10-card deck-drawn hand shared across ALL 3 rounds (+1 draw before R2 & R3).
- Card types: Units (Melee/Ranged/Siege, power 3..10), Spy (gives opponent 4 power, draws 2 cards!),
  Horn (doubles a row's power), Weather (sets a row's units to 1), Scorch (destroys highest non-hero unit(s) on board).
- On your turn: play 1 card OR Pass for the round. Once passed, you cannot act until the next round.
- First player to win 2 rounds wins the match (round tie awards a crown to both!).
- Core challenge: card advantage, knowing WHEN to pass/concede Round 1, and Round 2 bleed tactics.
"""
from __future__ import annotations

import math
import random
import time
from typing import Callable

from enterplayer3.games.common import choose_with_leafnet, load_shared_head

ANCHORS = ("gw_random", "gw_aggro", "gw_tempo", "gw_bleed")

GUIDES = {
    "gw_random": "Uniform random legal card play or pass in 3-Round Battler.",
    "gw_aggro": "Over-commits high-power units early and rarely passes until hand is depleted.",
    "gw_tempo": "Card-advantage aware bot that passes when comfortably ahead or far behind in Round 1.",
    "gw_bleed": "Full 3-round resource-pacing bot optimizing Spy timing, Scorch/Weather swings, Horn combos, and R2 bleed.",
}


def _build_deck(rng: random.Random) -> list[dict]:
    deck = [
        {"kind": "unit", "row": 0, "power": 4},
        {"kind": "unit", "row": 0, "power": 5},
        {"kind": "unit", "row": 0, "power": 7},
        {"kind": "unit", "row": 0, "power": 10, "hero": True},
        {"kind": "unit", "row": 1, "power": 4},
        {"kind": "unit", "row": 1, "power": 6},
        {"kind": "unit", "row": 1, "power": 8},
        {"kind": "unit", "row": 2, "power": 5},
        {"kind": "unit", "row": 2, "power": 6},
        {"kind": "unit", "row": 2, "power": 9},
        {"kind": "spy", "row": 0, "power": 4},
        {"kind": "horn", "row": 0, "power": 0},
        {"kind": "horn", "row": 1, "power": 0},
        {"kind": "weather", "row": 0, "power": 0},
        {"kind": "weather", "row": 1, "power": 0},
        {"kind": "scorch", "row": -1, "power": 0},
    ]
    rng.shuffle(deck)
    return deck


def _row_power(units: list[dict], weathered: bool, horned: bool) -> int:
    total = 0
    for u in units:
        if u.get("hero"):
            total += u["power"]
        else:
            p = 1 if weathered else u["power"]
            if horned:
                p *= 2
            total += p
    return total


def total_power(state: dict, p: int) -> int:
    return sum(
        _row_power(state["board"][p][r], state["weather"][r], state["horns"][p][r])
        for r in range(3)
    )


def _card_swing(state: dict, p: int, card: dict) -> float:
    """Immediate board-power delta + card-advantage value of playing `card`."""
    opp = 1 - p
    kind = card["kind"]
    if kind == "unit":
        r = card["row"]
        if card.get("hero"):
            return float(card["power"])
        pw = 1 if state["weather"][r] else card["power"]
        if state["horns"][p][r]:
            pw *= 2
        return float(pw)
    if kind == "spy":
        # Gives opp 4 power, gains +2 cards (~+12 latent value in R1/R2)
        return -4.0 + (11.0 if state["round"] < 3 else 6.0)
    if kind == "horn":
        r = card["row"]
        if state["horns"][p][r]:
            return 0.0
        cur = _row_power(state["board"][p][r], state["weather"][r], False)
        nxt = _row_power(state["board"][p][r], state["weather"][r], True)
        return float(nxt - cur)
    if kind == "weather":
        r = card["row"]
        if state["weather"][r]:
            return 0.0
        op_drop = _row_power(state["board"][opp][r], False, state["horns"][opp][r]) - _row_power(state["board"][opp][r], True, state["horns"][opp][r])
        my_drop = _row_power(state["board"][p][r], False, state["horns"][p][r]) - _row_power(state["board"][p][r], True, state["horns"][p][r])
        return float(op_drop - my_drop)
    if kind == "scorch":
        mx = 0
        for pl in (0, 1):
            for r in range(3):
                for u in state["board"][pl][r]:
                    if not u.get("hero"):
                        val = (1 if state["weather"][r] else u["power"]) * (2 if state["horns"][pl][r] else 1)
                        if val > mx:
                            mx = val
        if mx == 0:
            return 0.0
        op_loss = my_loss = 0
        for pl in (0, 1):
            for r in range(3):
                for u in state["board"][pl][r]:
                    if not u.get("hero"):
                        val = (1 if state["weather"][r] else u["power"]) * (2 if state["horns"][pl][r] else 1)
                        if val == mx:
                            if pl == opp:
                                op_loss += val
                            else:
                                my_loss += val
        return float(op_loss - my_loss)
    return 0.0


def _apply_card(state: dict, p: int, idx: int) -> None:
    opp = 1 - p
    card = state["hands"][p].pop(idx)
    kind = card["kind"]
    if kind == "unit":
        state["board"][p][card["row"]].append(card)
    elif kind == "spy":
        state["board"][opp][0].append({"kind": "unit", "row": 0, "power": card["power"]})
        for _ in range(2):
            if state["decks"][p]:
                state["hands"][p].append(state["decks"][p].pop())
    elif kind == "horn":
        state["horns"][p][card["row"]] = True
    elif kind == "weather":
        state["weather"][card["row"]] = True
    elif kind == "scorch":
        mx = 0
        for pl in (0, 1):
            for r in range(3):
                for u in state["board"][pl][r]:
                    if not u.get("hero"):
                        val = (1 if state["weather"][r] else u["power"]) * (2 if state["horns"][pl][r] else 1)
                        if val > mx:
                            mx = val
        if mx > 0:
            for pl in (0, 1):
                for r in range(3):
                    state["board"][pl][r] = [
                        u for u in state["board"][pl][r]
                        if u.get("hero") or ((1 if state["weather"][r] else u["power"]) * (2 if state["horns"][pl][r] else 1)) != mx
                    ]


def _score_action(state: dict, p: int, act: int, mode: str) -> tuple[float, list[float]]:
    """act == -1 means PASS; act >= 0 means play hand[act]."""
    opp = 1 - p
    my_pw = total_power(state, p)
    op_pw = total_power(state, opp)
    diff = my_pw - op_pw
    my_cards = len(state["hands"][p])
    op_cards = len(state["hands"][opp])
    card_adv = my_cards - op_cards
    must_win = state["crowns"][opp] == 1
    op_passed = state["passed"][opp]

    if act == -1:
        # Evaluate passing
        if op_passed and diff > 0:
            sc = 25.0  # Already won the round! Never waste cards!
        elif must_win and diff <= 0:
            sc = -20.0  # Passing loses the match!
        elif mode == "aggro":
            sc = -5.0 if my_cards > 0 else 5.0
        else:
            # Strategic pass in R1 (or R2 if up 1 crown) to preserve card advantage!
            if state["round"] == 1:
                if diff >= 12 and card_adv >= 0:
                    sc = 9.0
                elif diff <= -10 and card_adv <= 0:
                    sc = 8.5  # Smart concede R1 to protect card advantage!
                elif op_passed and diff < 0 and my_cards <= op_cards:
                    sc = 4.0
                else:
                    sc = -1.5
            elif state["round"] == 2 and state["crowns"][p] == 1:
                # Dry-pass or bleed decision!
                if mode == "bleed" and card_adv >= 1 and my_cards >= 3:
                    sc = -1.0  # Keep bleeding opponent!
                elif diff >= 8 or card_adv <= 0:
                    sc = 7.5
                else:
                    sc = 2.0
            else:
                sc = -15.0 if my_cards > 0 else 5.0
        feat12 = [
            1.0, 0.0, math.tanh(diff / 15.0), card_adv / 5.0,
            1.0 if op_passed else 0.0, 1.0 if must_win else 0.0,
            state["round"] / 3.0, my_cards / 10.0, op_cards / 10.0,
            state["crowns"][p], state["crowns"][opp], 0.0,
        ]
        return sc, feat12

    card = state["hands"][p][act]
    sw = _card_swing(state, p, card)
    # If opponent already passed and we're behind, prefer the cheapest card that overtakes them!
    if op_passed and diff <= 0:
        overtake = (diff + sw) > 0
        sc = (14.0 - 0.35 * sw) if overtake else (sw * 0.5 - 2.0)
    else:
        # Save high-value finishers (Hero/Scorch/Horn) for later unless R3
        save_pen = 0.0
        if state["round"] < 3:
            if card.get("hero"):
                save_pen = -2.0
            elif card["kind"] == "scorch" and sw < 8:
                save_pen = -5.0
            elif card["kind"] == "horn" and sw < 6:
                save_pen = -4.0
        sc = sw + save_pen + (3.0 if card["kind"] == "spy" and state["round"] < 3 else 0.0)

    feat12 = [
        0.0, math.tanh(sw / 10.0), math.tanh((diff + sw) / 15.0), card_adv / 5.0,
        1.0 if op_passed else 0.0, 1.0 if must_win else 0.0,
        state["round"] / 3.0, my_cards / 10.0, op_cards / 10.0,
        1.0 if card["kind"] == "spy" else 0.0,
        1.0 if card["kind"] in ("scorch", "weather", "horn") else 0.0,
        1.0 if card.get("hero") else 0.0,
    ]
    return sc, feat12


def make_bot(name: str) -> Callable:
    head = load_shared_head(name, "gwent") if name not in GUIDES else None

    def act(obs: dict) -> int:
        state, p = obs["state"], obs["player"]
        hand = state["hands"][p]
        acts = [-1] + list(range(len(hand)))
        if len(acts) == 1:
            return -1
        if name == "gw_random":
            return random.Random(obs["seed"]).choice(acts)
        mode = name[3:] if name in GUIDES else "bleed"
        bases, extras = [], []
        for a in acts:
            sc, f12 = _score_action(state, p, a, mode)
            bases.append(sc)
            extras.append(f12)

        if head is not None:
            opp = 1 - p
            ctx6 = [
                state["round"] / 3.0,
                math.tanh((total_power(state, p) - total_power(state, opp)) / 15.0),
                (len(hand) - len(state["hands"][opp])) / 5.0,
                float(state["crowns"][p] - state["crowns"][opp]),
                1.0 if state["passed"][opp] else 0.0,
                len(hand) / 10.0,
            ]
            chosen = choose_with_leafnet(bases, extras, ctx6, head)
            return acts[chosen]
        return acts[max(range(len(bases)), key=lambda i: bases[i])]

    return act


def play_match(bot0, bot1, seed: int, record_frames: bool = True) -> dict:
    rng0 = random.Random(seed * 2)
    rng1 = random.Random(seed * 2 + 1)
    d0 = _build_deck(rng0)
    d1 = _build_deck(rng1)
    state = {
        "decks": [d0[10:], d1[10:]],
        "hands": [d0[:10], d1[:10]],
        "board": [[[], [], []], [[], [], []]],
        "horns": [[False, False, False], [False, False, False]],
        "weather": [False, False, False],
        "passed": [False, False],
        "crowns": [0, 0],
        "round": 1,
    }
    times = [[], []]
    frames = []
    p = 0
    turn = 0

    for rnd in (1, 2, 3):
        state["round"] = rnd
        state["board"] = [[[], [], []], [[], [], []]]
        state["horns"] = [[False, False, False], [False, False, False]]
        state["weather"] = [False, False, False]
        state["passed"] = [False, False]
        if rnd > 1:
            for pl in (0, 1):
                if state["decks"][pl]:
                    state["hands"][pl].append(state["decks"][pl].pop())

        while not (state["passed"][0] and state["passed"][1]):
            if state["passed"][p]:
                p = 1 - p
                continue
            turn += 1
            bot = bot0 if p == 0 else bot1
            t0 = time.perf_counter()
            a = int(bot({"state": state, "player": p, "turn": turn, "seed": seed * 191 + turn}))
            times[p].append((time.perf_counter() - t0) * 1000.0)
            if a < 0 or a >= len(state["hands"][p]):
                state["passed"][p] = True
                act_str = "pass"
            else:
                act_str = state["hands"][p][a]["kind"]
                _apply_card(state, p, a)
            if record_frames:
                frames.append({
                    "turn": turn, "round": rnd, "player": p, "action": act_str,
                    "power": [total_power(state, 0), total_power(state, 1)],
                    "cards": [len(state["hands"][0]), len(state["hands"][1])],
                    "crowns": state["crowns"][:], "passed": state["passed"][:],
                })
            p = 1 - p

        pw0, pw1 = total_power(state, 0), total_power(state, 1)
        if pw0 >= pw1:
            state["crowns"][0] += 1
        if pw1 >= pw0:
            state["crowns"][1] += 1
        if state["crowns"][0] >= 2 or state["crowns"][1] >= 2:
            break

    c0, c1 = state["crowns"]
    score = 1.0 if c0 > c1 else (0.0 if c0 < c1 else 0.5)
    return {
        "score": score,
        "crowns": [c0, c1],
        "reason": f"crowns:{c0}-{c1}",
        "times": times,
        "frames": frames or [{"turn": 0, "round": 1, "power": [0, 0], "cards": [10, 10], "crowns": [0, 0]}],
    }
