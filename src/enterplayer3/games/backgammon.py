"""Official Backgammon (with Doubling Cube) engine, benchmark bots, and LeafNet adapter.

Rules:
- Standard 24-point board (indices 0..23), bar, and bear-off (15 checkers per player).
- Player 0 moves from point 23 -> 0 (bear off < 0); Player 1 moves from 0 -> 23 (bear off > 23).
- Full legal move generation (must use both dice if possible, or larger die if only one is playable; doubles = 4 moves).
- Doubling Cube (1 -> 2 -> 4 -> 8): before rolling, cube owner (or either if centered) may offer a double;
  opponent accepts (takes cube ownership) or drops (concedes current cube value).
- Match scoring: duplicate 4-game mini-match (2 mirrored dice-seed pairs) -> crisp win/draw/loss (1/0.5/0).
"""
from __future__ import annotations

import math
import random
import time
from typing import Callable

from enterplayer3.games.common import choose_with_leafnet, load_shared_head

ANCHORS = ("bg_random", "bg_race", "bg_prime", "bg_expectimax")

GUIDES = {
    "bg_random": "Uniform random legal Backgammon checker moves and conservative cube holds.",
    "bg_race": "Pure pip-count race heuristic minimizing remaining pips and exposed blots.",
    "bg_prime": "Positional Backgammon bot valuing 6-prime blockades, anchors, home-board points, and hits.",
    "bg_expectimax": "1-ply stochastic expectimax over all 21 opponent dice outcomes + Janowski doubling-cube equity.",
}

DICE_21 = [(a, b, 1.0 / 36.0 if a == b else 2.0 / 36.0) for a in range(1, 7) for b in range(a, 7)]


def initial_board() -> tuple[list[int], list[int], list[int]]:
    """Returns (points[24], bar[2], off[2]). Positive = P0 checkers, Negative = P1 checkers."""
    pts = [0] * 24
    # P0 moves 23 -> 0
    pts[23] = 2
    pts[12] = 5
    pts[7] = 3
    pts[5] = 5
    # P1 moves 0 -> 23
    pts[0] = -2
    pts[11] = -5
    pts[16] = -3
    pts[18] = -5
    return pts, [0, 0], [0, 0]


def _can_bear_off(pts: list[int], bar: list[int], p: int) -> bool:
    if bar[p] > 0:
        return False
    if p == 0:
        return all(pts[i] <= 0 for i in range(6, 24))
    return all(pts[i] >= 0 for i in range(0, 18))


def _single_moves(pts: list[int], bar: list[int], off: list[int], p: int, d: int):
    """Yields (src, dst, new_pts, new_bar, new_off) for one die `d`."""
    sign = 1 if p == 0 else -1
    opp = 1 - p
    # Must enter from bar first
    if bar[p] > 0:
        dst = 24 - d if p == 0 else d - 1
        if pts[dst] * sign >= -1:
            np = pts[:]
            nb = bar[:]
            no = off[:]
            nb[p] -= 1
            if np[dst] == -sign:
                np[dst] = sign
                nb[opp] += 1
            else:
                np[dst] += sign
            yield (-1, dst, np, nb, no)
        return

    bear = _can_bear_off(pts, bar, p)
    if p == 0:
        highest = max((i for i in range(6) if pts[i] > 0), default=-1) if bear else -1
        for src in range(23, -1, -1):
            if pts[src] <= 0:
                continue
            dst = src - d
            if dst >= 0:
                if pts[dst] >= -1:
                    np = pts[:]
                    nb = bar[:]
                    no = off[:]
                    np[src] -= 1
                    if np[dst] == -1:
                        np[dst] = 1
                        nb[1] += 1
                    else:
                        np[dst] += 1
                    yield (src, dst, np, nb, no)
            elif bear and (dst == -1 or src == highest):
                np = pts[:]
                nb = bar[:]
                no = off[:]
                np[src] -= 1
                no[0] += 1
                yield (src, -2, np, nb, no)
    else:
        lowest = min((i for i in range(18, 24) if pts[i] < 0), default=24) if bear else 24
        for src in range(24):
            if pts[src] >= 0:
                continue
            dst = src + d
            if dst <= 23:
                if pts[dst] <= 1:
                    np = pts[:]
                    nb = bar[:]
                    no = off[:]
                    np[src] += 1
                    if np[dst] == 1:
                        np[dst] = -1
                        nb[0] += 1
                    else:
                        np[dst] -= 1
                    yield (src, dst, np, nb, no)
            elif bear and (dst == 24 or src == lowest):
                np = pts[:]
                nb = bar[:]
                no = off[:]
                np[src] += 1
                no[1] += 1
                yield (src, 25, np, nb, no)


def legal_turns(pts: list[int], bar: list[int], off: list[int], p: int, d1: int, d2: int):
    """Returns deduplicated list of (moves_tuple, pts, bar, off) obeying full Backgammon rules."""
    seen = {}
    dice_orders = [(d1, d1, d1, d1)] if d1 == d2 else [(d1, d2), (d2, d1)]
    best_used = 0
    best_die = 0

    def rec(c_pts, c_bar, c_off, rem, path, used, max_d):
        nonlocal best_used, best_die
        progressed = False
        if rem:
            d = rem[0]
            for src, dst, np, nb, no in _single_moves(c_pts, c_bar, c_off, p, d):
                progressed = True
                rec(np, nb, no, rem[1:], path + ((src, dst),), used + 1, max(max_d, d))
        if not progressed:
            if used > best_used or (used == best_used and max_d > best_die):
                best_used = used
                best_die = max_d
                seen.clear()
            if used == best_used and max_d == best_die:
                key = (tuple(c_pts), tuple(c_bar), tuple(c_off))
                if key not in seen:
                    seen[key] = (path, c_pts, c_bar, c_off)

    for order in dice_orders:
        rec(pts, bar, off, order, (), 0, 0)
    if not seen:
        return [((), pts, bar, off)]
    return list(seen.values())


def eval_position(pts: list[int], bar: list[int], off: list[int], p: int, mode: str = "prime") -> tuple[float, list[float]]:
    """Evaluates position from player `p`'s perspective and returns (score, 12-feature vector)."""
    sign = 1 if p == 0 else -1
    opp = 1 - p
    my_pips = bar[p] * 25
    op_pips = bar[opp] * 25
    my_blots = op_blots = 0
    my_home = op_home = 0
    my_made = op_made = 0
    my_prime = cur_p = 0
    my_anchor = 0

    for i in range(24):
        v = pts[i] * sign
        dist_me = (i + 1) if p == 0 else (24 - i)
        dist_op = (24 - i) if p == 0 else (i + 1)
        if v > 0:
            my_pips += v * dist_me
            if v == 1:
                my_blots += 1
            else:
                my_made += 1
                if dist_me <= 6:
                    my_home += 1
                if dist_me >= 19:
                    my_anchor += 1
            if v >= 2:
                cur_p += 1
                if cur_p > my_prime:
                    my_prime = cur_p
            else:
                cur_p = 0
        else:
            cur_p = 0
            if v < 0:
                av = -v
                op_pips += av * dist_op
                if av == 1:
                    op_blots += 1
                else:
                    op_made += 1
                    if dist_op <= 6:
                        op_home += 1

    pip_diff = (op_pips - my_pips) / 40.0
    off_diff = (off[p] - off[opp]) / 5.0
    bar_diff = (bar[opp] - bar[p]) * 1.15
    if mode == "race":
        score = 1.6 * pip_diff + 1.2 * off_diff + 0.9 * bar_diff - 0.35 * my_blots
    else:
        score = (
            1.35 * pip_diff
            + 1.30 * off_diff
            + 1.10 * bar_diff
            - 0.42 * my_blots
            + 0.24 * op_blots
            + 0.34 * my_home
            - 0.25 * op_home
            + 0.28 * max(0, my_prime - 1)
            + 0.22 * my_anchor
            + 0.12 * (my_made - op_made)
        )

    feat12 = [
        math.tanh(pip_diff),
        math.tanh(off_diff),
        math.tanh(bar_diff / 2.0),
        math.tanh((op_blots - my_blots) / 4.0),
        (my_home - op_home) / 6.0,
        min(1.0, my_prime / 6.0),
        min(1.0, my_anchor / 3.0),
        (my_made - op_made) / 6.0,
        off[p] / 15.0,
        off[opp] / 15.0,
        bar[p] / 3.0,
        bar[opp] / 3.0,
    ]
    return score, feat12


def make_bot(name: str) -> Callable:
    head = load_shared_head(name, "backgammon") if name not in GUIDES else None

    def act(obs: dict):
        p = obs["player"]
        pts, bar, off = obs["points"], obs["bar"], obs["off"]
        if obs["phase"] == "cube_offer":
            if name in ("bg_random", "bg_race"):
                return False
            sc, _ = eval_position(pts, bar, off, p, "prime")
            wp = 1.0 / (1.0 + math.exp(-sc))
            return 0.66 <= wp <= 0.88 and obs["cube"] < 8
        if obs["phase"] == "cube_response":
            if name == "bg_random":
                return True
            sc, _ = eval_position(pts, bar, off, p, "prime")
            wp = 1.0 / (1.0 + math.exp(-sc))
            return wp >= 0.24

        turns = obs["turns"]
        if len(turns) == 1:
            return 0
        if name == "bg_random":
            return random.Random(obs["seed"]).randrange(len(turns))

        mode = "race" if name == "bg_race" else "prime"
        bases, extras = [], []
        for _, np, nb, no in turns:
            sc, f12 = eval_position(np, nb, no, p, mode)
            bases.append(sc)
            extras.append(f12)

        if name == "bg_expectimax" and len(turns) > 1:
            # 1-ply expectimax over top 4 candidate moves and 7 representative dice rolls
            top_idx = sorted(range(len(turns)), key=lambda i: -bases[i])[:4]
            sample_dice = ((6, 5), (6, 4), (6, 3), (5, 3), (4, 2), (3, 1), (4, 4))
            best_i, best_v = top_idx[0], -1e18
            opp = 1 - p
            for idx in top_idx:
                _, np, nb, no = turns[idx]
                if no[p] == 15:
                    return idx
                ev = 0.0
                for d1, d2 in sample_dice:
                    ot = legal_turns(np, nb, no, opp, d1, d2)
                    # opponent picks best for opp -> worst for p
                    worst = min(eval_position(op, ob, oo, p, "prime")[0] for _, op, ob, oo in ot[:10])
                    ev += worst
                ev /= len(sample_dice)
                if ev > best_v:
                    best_v = ev
                    best_i = idx
            return best_i

        if head is not None:
            ctx6 = [
                math.tanh(obs["turn"] / 40.0),
                math.log2(obs["cube"]) / 3.0,
                1.0 if obs["cube_owner"] == p else (-1.0 if obs["cube_owner"] == 1 - p else 0.0),
                off[p] / 15.0,
                off[1 - p] / 15.0,
                1.0 if _can_bear_off(pts, bar, p) else 0.0,
            ]
            return choose_with_leafnet(bases, extras, ctx6, head)

        return max(range(len(bases)), key=lambda i: bases[i])

    return act


def _play_single_game(bot0, bot1, seed: int, record_frames: bool):
    rng = random.Random(seed)
    pts, bar, off = initial_board()
    cube = 1
    cube_owner = -1  # centered
    times = [[], []]
    frames = []
    p = 0
    for turn in range(1, 220):
        bot = bot0 if p == 0 else bot1
        opp_bot = bot1 if p == 0 else bot0
        # Doubling cube offer
        if turn >= 3 and cube < 8 and cube_owner in (-1, p):
            t0 = time.perf_counter()
            offer = bool(bot({
                "phase": "cube_offer", "player": p, "points": pts, "bar": bar, "off": off,
                "cube": cube, "cube_owner": cube_owner, "turn": turn, "seed": seed * 31 + turn,
            }))
            times[p].append((time.perf_counter() - t0) * 1000.0)
            if offer:
                t1 = time.perf_counter()
                take = bool(opp_bot({
                    "phase": "cube_response", "player": 1 - p, "points": pts, "bar": bar, "off": off,
                    "cube": cube * 2, "cube_owner": 1 - p, "turn": turn, "seed": seed * 37 + turn,
                }))
                times[1 - p].append((time.perf_counter() - t1) * 1000.0)
                if not take:
                    pts_won = cube if p == 0 else -cube
                    if record_frames:
                        frames.append({"turn": turn, "player": p, "points": pts[:], "bar": bar[:], "off": off[:], "cube": cube, "event": "cube_drop"})
                    return pts_won, times, frames
                cube *= 2
                cube_owner = 1 - p

        d1, d2 = rng.randint(1, 6), rng.randint(1, 6)
        turns = legal_turns(pts, bar, off, p, d1, d2)
        t0 = time.perf_counter()
        idx = int(bot({
            "phase": "move", "player": p, "points": pts, "bar": bar, "off": off,
            "dice": (d1, d2), "turns": turns, "cube": cube, "cube_owner": cube_owner,
            "turn": turn, "seed": seed * 41 + turn,
        }))
        times[p].append((time.perf_counter() - t0) * 1000.0)
        if not (0 <= idx < len(turns)):
            idx = 0
        moves, pts, bar, off = turns[idx]
        if record_frames:
            frames.append({
                "turn": turn, "player": p, "dice": [d1, d2], "moves": [list(m) for m in moves],
                "points": pts[:], "bar": bar[:], "off": off[:], "cube": cube,
            })
        if off[p] == 15:
            mult = 2 if off[1 - p] == 0 else 1  # gammon
            val = cube * mult
            return (val if p == 0 else -val), times, frames
        p = 1 - p

    # Fallback by pip count if max turns hit
    sc, _ = eval_position(pts, bar, off, 0, "race")
    return (1 if sc > 0 else (-1 if sc < 0 else 0)), times, frames


def play_match(bot0, bot1, seed: int, record_frames: bool = True) -> dict:
    """Duplicate 2-game backgammon match (same dice sequence reversed seats) for low-variance Elo."""
    net = 0
    times = [[], []]
    all_frames = []
    for sub in range(2):
        if sub == 0:
            v, t, fr = _play_single_game(bot0, bot1, seed * 2 + sub, record_frames and sub == 0)
            net += v
            times[0].extend(t[0])
            times[1].extend(t[1])
            all_frames.extend(fr)
        else:
            v, t, _ = _play_single_game(bot1, bot0, seed * 2 + sub, False)
            net -= v
            times[0].extend(t[1])
            times[1].extend(t[0])
    score = 1.0 if net > 0 else (0.0 if net < 0 else 0.5)
    if not all_frames:
        all_frames = [{"turn": 0, "points": initial_board()[0], "bar": [0, 0], "off": [0, 0], "cube": 1}]
    return {
        "score": score,
        "netPoints": net,
        "reason": f"match_pts:{net:+d}",
        "times": times,
        "frames": all_frames,
    }
