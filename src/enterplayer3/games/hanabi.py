"""Official 2-Player Cooperative Hanabi (Duplicate Deal Elo Format) + Theory-of-Mind ladder + LeafNet adapter.

Rules (official 2-player Hanabi):
- 50-card deck: 5 colors x ranks [1,1,1, 2,2, 3,3, 4,4, 5]. Hand size = 5 cards each.
- You see your partner's hand, NOT your own (only hints received on your own cards!).
- 8 info tokens, 3 fuse (life) tokens. Actions: Play(slot), Discard(slot), HintColor(c), HintRank(r).
- Duplicate Cooperative Elo Match: Player A and Player B each play the *exact same* 2 shuffled decks
  paired with a deterministic cooperative partner (`hn_conventions`), and higher combined fireworks score (0..50) wins!
"""
from __future__ import annotations

import math
import random
import time
from typing import Callable

from enterplayer3.games.common import choose_with_leafnet, load_shared_head

ANCHORS = ("hn_naive", "hn_safe", "hn_conventions", "hn_smartbot")

GUIDES = {
    "hn_naive": "Basic Hanabi bot that plays any hinted card and discards oldest unhinted cards.",
    "hn_safe": "Conservative Hanabi bot that only plays guaranteed-safe cards and hints playable ranks/colors.",
    "hn_conventions": "Convention-aware Hanabi bot using finesse-safe playability deduction, chop-discard, and save hints for 5s.",
    "hn_smartbot": "Full belief-tracking Hanabi partner tracking exact remaining-card counts, playable probabilities, and critical saves.",
}

RANKS = (1, 1, 1, 2, 2, 3, 3, 4, 4, 5)


def _new_deck(rng: random.Random) -> list[tuple[int, int]]:
    deck = [(c, r) for c in range(5) for r in RANKS]
    rng.shuffle(deck)
    return deck


def _make_card_knowledge():
    # Exact set of possible (color, rank) pairs for a card in my hand
    return {"color": None, "rank": None, "not_colors": set(), "not_ranks": set()}


def _possible_cards(know: dict, visible_counts: dict[tuple[int, int], int]) -> list[tuple[tuple[int, int], int]]:
    out = []
    for c in range(5):
        if know["color"] is not None and c != know["color"]:
            continue
        if c in know["not_colors"]:
            continue
        for r in range(1, 6):
            if know["rank"] is not None and r != know["rank"]:
                continue
            if r in know["not_ranks"]:
                continue
            total = 3 if r == 1 else (1 if r == 5 else 2)
            rem = total - visible_counts.get((c, r), 0)
            if rem > 0:
                out.append(((c, r), rem))
    return out


def _card_probs(know: dict, fireworks: list[int], visible_counts: dict[tuple[int, int], int]) -> tuple[float, float, float]:
    """Returns (p_playable, p_useless, p_critical) from exact remaining-card belief state."""
    poss = _possible_cards(know, visible_counts)
    tot = sum(w for _, w in poss)
    if tot == 0:
        return 0.0, 0.0, 0.0
    p_play = sum(w for (c, r), w in poss if fireworks[c] + 1 == r) / tot
    p_dead = sum(w for (c, r), w in poss if r <= fireworks[c]) / tot
    p_crit = sum(w for (c, r), w in poss if r > fireworks[c] and (r == 5 or visible_counts.get((c, r), 0) >= (2 if r == 1 else 1))) / tot
    return p_play, p_dead, p_crit


def _legal_actions(state: dict, p: int) -> list[tuple]:
    hand = state["hands"][p]
    opp_hand = state["hands"][1 - p]
    acts = []
    for i in range(len(hand)):
        acts.append(("play", i))
    if state["info"] < 8:
        for i in range(len(hand)):
            acts.append(("discard", i))
    if state["info"] > 0:
        cols = sorted({c for c, _ in opp_hand})
        rnks = sorted({r for _, r in opp_hand})
        for c in cols:
            acts.append(("hint_c", c))
        for r in rnks:
            acts.append(("hint_r", r))
    return acts


def _score_action(state: dict, p: int, act: tuple, mode: str) -> tuple[float, list[float]]:
    fireworks = state["fireworks"]
    my_know = state["know"][p]
    opp_hand = state["hands"][1 - p]
    opp_know = state["know"][1 - p]

    # Count all visible cards (fireworks + discard + partner hand)
    vis: dict[tuple[int, int], int] = {}
    for c in range(5):
        for r in range(1, fireworks[c] + 1):
            vis[(c, r)] = vis.get((c, r), 0) + 1
    for card in state["discard"]:
        vis[card] = vis.get(card, 0) + 1
    for card in opp_hand:
        vis[card] = vis.get(card, 0) + 1

    kind, val = act
    p_play = p_dead = p_crit = 0.0
    hint_playable = hint_new_info = hint_save5 = 0.0

    if kind == "play":
        p_play, p_dead, p_crit = _card_probs(my_know[val], fireworks, vis)
        if mode == "naive":
            hinted = 1.0 if (my_know[val]["color"] is not None or my_know[val]["rank"] is not None) else 0.0
            score = 2.0 * p_play + 0.8 * hinted - 1.5 * (1.0 - p_play)
        else:
            risk_pen = 5.5 if state["fuses"] == 1 else 3.2
            score = 4.2 * p_play - risk_pen * (1.0 - p_play) + (0.6 if p_play >= 0.999 else 0.0)
    elif kind == "discard":
        p_play, p_dead, p_crit = _card_probs(my_know[val], fireworks, vis)
        chop_bonus = 0.45 * (1.0 - val / max(1, len(my_know) - 1))  # oldest slot = chop
        low_info = 1.4 if state["info"] <= 2 else 0.4
        score = low_info + 2.2 * p_dead - 2.6 * p_crit - 1.5 * p_play + chop_bonus
    else:
        # Hinting partner
        for (c, r), k in zip(opp_hand, opp_know):
            matches = (c == val) if kind == "hint_c" else (r == val)
            if matches:
                already = (k["color"] is not None) if kind == "hint_c" else (k["rank"] is not None)
                if not already:
                    hint_new_info += 1.0
                if fireworks[c] + 1 == r:
                    hint_playable += 1.0 if not already else 0.2
                if r == 5 and k["rank"] is None:
                    hint_save5 += 1.0
        if mode == "naive":
            score = 0.6 * hint_playable + 0.2 * hint_new_info
        elif mode == "safe":
            score = 1.8 * hint_playable + 0.35 * hint_new_info
        else:
            score = 2.4 * hint_playable + 1.6 * hint_save5 + 0.45 * hint_new_info - (0.6 if state["info"] <= 1 else 0.0)

    feat12 = [
        p_play,
        p_dead,
        p_crit,
        min(1.0, hint_playable / 2.0),
        min(1.0, hint_new_info / 3.0),
        min(1.0, hint_save5),
        1.0 if kind == "play" else 0.0,
        1.0 if kind == "discard" else 0.0,
        1.0 if kind in ("hint_c", "hint_r") else 0.0,
        state["info"] / 8.0,
        state["fuses"] / 3.0,
        sum(fireworks) / 25.0,
    ]
    return score, feat12


def make_bot(name: str) -> Callable:
    head = load_shared_head(name, "hanabi") if name not in GUIDES else None

    def act(obs: dict) -> int:
        state, p, acts = obs["state"], obs["player"], obs["actions"]
        if len(acts) == 1:
            return 0
        mode = name[3:] if name in GUIDES else "smartbot"
        bases, extras = [], []
        for a in acts:
            sc, f12 = _score_action(state, p, a, mode)
            bases.append(sc)
            extras.append(f12)

        if head is not None:
            ctx6 = [
                state["info"] / 8.0,
                state["fuses"] / 3.0,
                sum(state["fireworks"]) / 25.0,
                len(state["deck"]) / 40.0,
                len(state["discard"]) / 25.0,
                1.0 if state["final_turns"] is not None else 0.0,
            ]
            return choose_with_leafnet(bases, extras, ctx6, head)
        return max(range(len(bases)), key=lambda i: bases[i])

    return act


def _play_coop_game(agent_fn, partner_fn, seed: int, record_frames: bool):
    rng = random.Random(seed)
    deck = _new_deck(rng)
    hands = [[deck.pop() for _ in range(5)], [deck.pop() for _ in range(5)]]
    know = [[_make_card_knowledge() for _ in range(5)], [_make_card_knowledge() for _ in range(5)]]
    state = {
        "deck": deck,
        "hands": hands,
        "know": know,
        "fireworks": [0, 0, 0, 0, 0],
        "discard": [],
        "info": 8,
        "fuses": 3,
        "final_turns": None,
    }
    agent_times = []
    frames = []
    p = 0
    for turn in range(1, 90):
        acts = _legal_actions(state, p)
        fn = agent_fn if p == 0 else partner_fn
        t0 = time.perf_counter()
        idx = int(fn({"state": state, "player": p, "actions": acts, "turn": turn, "seed": seed * 173 + turn}))
        dt = (time.perf_counter() - t0) * 1000.0
        if p == 0:
            agent_times.append(dt)
        if not (0 <= idx < len(acts)):
            idx = 0
        kind, val = acts[idx]
        if kind == "play":
            c, r = state["hands"][p].pop(val)
            state["know"][p].pop(val)
            if state["fireworks"][c] + 1 == r:
                state["fireworks"][c] = r
                if r == 5 and state["info"] < 8:
                    state["info"] += 1
            else:
                state["fuses"] -= 1
                state["discard"].append((c, r))
            if state["deck"]:
                state["hands"][p].append(state["deck"].pop())
                state["know"][p].append(_make_card_knowledge())
        elif kind == "discard":
            card = state["hands"][p].pop(val)
            state["know"][p].pop(val)
            state["discard"].append(card)
            state["info"] = min(8, state["info"] + 1)
            if state["deck"]:
                state["hands"][p].append(state["deck"].pop())
                state["know"][p].append(_make_card_knowledge())
        elif kind == "hint_c":
            state["info"] -= 1
            for (c, _), k in zip(state["hands"][1 - p], state["know"][1 - p]):
                if c == val:
                    k["color"] = val
                else:
                    k["not_colors"].add(val)
        elif kind == "hint_r":
            state["info"] -= 1
            for (_, r), k in zip(state["hands"][1 - p], state["know"][1 - p]):
                if r == val:
                    k["rank"] = val
                else:
                    k["not_ranks"].add(val)

        if record_frames:
            frames.append({
                "turn": turn, "player": p, "action": f"{kind}:{val}",
                "fireworks": state["fireworks"][:], "info": state["info"], "fuses": state["fuses"],
                "deck": len(state["deck"]), "score": sum(state["fireworks"]),
            })

        if state["fuses"] <= 0:
            return 0, agent_times, frames
        if sum(state["fireworks"]) == 25:
            return 25, agent_times, frames
        if not state["deck"]:
            if state["final_turns"] is None:
                state["final_turns"] = 2
            else:
                state["final_turns"] -= 1
                if state["final_turns"] <= 0:
                    break
        p = 1 - p

    return sum(state["fireworks"]), agent_times, frames


def play_match(bot0, bot1, seed: int, record_frames: bool = True) -> dict:
    """Duplicate cooperative Hanabi duel: both bots play identical 2 decks with standard partner `hn_conventions`."""
    partner = make_bot("hn_conventions")
    s0 = s1 = 0
    times = [[], []]
    frames = []
    for sub in range(2):
        dseed = seed * 2 + sub
        sc0, t0, fr0 = _play_coop_game(bot0, partner, dseed, record_frames and sub == 0)
        sc1, t1, _ = _play_coop_game(bot1, partner, dseed, False)
        s0 += sc0
        s1 += sc1
        times[0].extend(t0)
        times[1].extend(t1)
        if sub == 0:
            frames = fr0
    score = 1.0 if s0 > s1 else (0.0 if s0 < s1 else 0.5)
    return {
        "score": score,
        "fireworks": [s0, s1],
        "reason": f"coop:{s0}-{s1}",
        "times": times,
        "frames": frames or [{"turn": 0, "fireworks": [0, 0, 0, 0, 0], "info": 8, "fuses": 3, "score": 0}],
    }
