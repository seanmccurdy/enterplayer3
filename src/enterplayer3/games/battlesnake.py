"""Official 11x11 Battlesnake (1v1) simultaneous-move engine, Voronoi ladder, and LeafNet adapter.

Rules (official Battlesnake Standard 1v1):
- 11x11 grid, 2 snakes starting at symmetric corners with length 3 and health 100.
- Simultaneous 4-direction moves (up/down/left/right); each turn health -= 1.
- Eating food restores health to 100 and grows tail by +1.
- Wall collision, body collision, health <= 0, or losing/tying head-to-head collision eliminates snake.
- Voronoi territory & flood-fill mobility ladder (`bs_random`, `bs_safe`, `bs_food`, `bs_voronoi`).
"""
from __future__ import annotations

from collections import deque
import math
import random
import time
from typing import Callable

from enterplayer3.games.common import choose_with_leafnet, load_shared_head

ANCHORS = ("bs_random", "bs_safe", "bs_food", "bs_voronoi")

GUIDES = {
    "bs_random": "Uniform random legal non-wall Battlesnake moves.",
    "bs_safe": "Flood-fill survival bot maximizing reachable open cells.",
    "bs_food": "Aggressive food-seeking bot balancing length growth and immediate survival.",
    "bs_voronoi": "Simultaneous Voronoi territory & head-to-head cutoff Battlesnake tactical bot.",
}

SIZE = 11
DIRS = ((0, -1), (0, 1), (-1, 0), (1, 0))  # U, D, L, R
DIR_NAMES = ("U", "D", "L", "R")


def _in_bounds(x: int, y: int) -> bool:
    return 0 <= x < SIZE and 0 <= y < SIZE


def _flood_fill(start: tuple[int, int], blocked: set[tuple[int, int]], limit: int = 60) -> int:
    if not _in_bounds(*start) or start in blocked:
        return 0
    seen = {start}
    q = deque([start])
    while q and len(seen) < limit:
        x, y = q.popleft()
        for dx, dy in DIRS:
            nx, ny = x + dx, y + dy
            if _in_bounds(nx, ny) and (nx, ny) not in blocked and (nx, ny) not in seen:
                seen.add((nx, ny))
                q.append((nx, ny))
    return len(seen)


def _voronoi(my_head: tuple[int, int], op_head: tuple[int, int], blocked: set[tuple[int, int]], my_len: int, op_len: int) -> tuple[int, int]:
    """Simultaneous BFS Voronoi territory count (my_cells, op_cells)."""
    dist = {}
    q = deque()
    if _in_bounds(*my_head) and my_head not in blocked:
        dist[my_head] = (0, 0)
        q.append((my_head, 0, 0))
    if _in_bounds(*op_head) and op_head not in blocked and op_head != my_head:
        dist[op_head] = (0, 1)
        q.append((op_head, 0, 1))
    my_c = op_c = 0
    while q:
        (x, y), d, owner = q.popleft()
        if owner == 0:
            my_c += 1
        elif owner == 1:
            op_c += 1
        for dx, dy in DIRS:
            nx, ny = x + dx, y + dy
            if not _in_bounds(nx, ny) or (nx, ny) in blocked:
                continue
            prev = dist.get((nx, ny))
            if prev is None:
                dist[(nx, ny)] = (d + 1, owner)
                q.append(((nx, ny), d + 1, owner))
            elif prev[0] == d + 1 and prev[1] != owner and prev[1] != -1:
                # Tie goes to longer snake on head-to-head
                if my_len > op_len:
                    dist[(nx, ny)] = (d + 1, 0)
                elif op_len > my_len:
                    dist[(nx, ny)] = (d + 1, 1)
                else:
                    dist[(nx, ny)] = (d + 1, -1)
    return my_c, op_c


def _eval_move(obs: dict, d_idx: int, mode: str) -> tuple[float, list[float]]:
    me = obs["snakes"][obs["player"]]
    op = obs["snakes"][1 - obs["player"]]
    food = obs["food"]
    hx, hy = me["body"][0]
    dx, dy = DIRS[d_idx]
    nx, ny = hx + dx, hy + dy
    if not _in_bounds(nx, ny):
        return -100.0, [-1.0] * 12

    # Occupied cells (excluding tail tips which vacate unless growing)
    blocked = set(me["body"][:-1]) | set(op["body"][:-1])
    if (nx, ny) in blocked:
        return -95.0, [-1.0] * 12

    my_len = len(me["body"])
    op_len = len(op["body"])
    ox, oy = op["body"][0]

    # Check immediate head-to-head danger/kill
    h2h_dist = abs(nx - ox) + abs(ny - oy)
    h2h_bonus = 0.0
    if h2h_dist == 1:
        h2h_bonus = 1.4 if my_len > op_len else (-3.2 if my_len < op_len else -1.8)

    new_blocked = blocked | {(nx, ny)}
    space = _flood_fill((nx, ny), blocked, limit=65)
    vor_me, vor_op = _voronoi((nx, ny), (ox, oy), new_blocked, my_len, op_len)
    vor_diff = (vor_me - vor_op) / 25.0

    # Nearest food distance
    min_food = min((abs(nx - fx) + abs(ny - fy) for fx, fy in food), default=12)
    ate = 1.0 if (nx, ny) in food else 0.0
    hunger = max(0.0, (65.0 - me["health"]) / 65.0)
    center = 1.0 - (abs(nx - 5) + abs(ny - 5)) / 10.0
    trap_pen = -5.0 if space < my_len else 0.0

    if mode == "safe":
        score = 2.5 * (space / 40.0) + trap_pen + 0.4 * center + 0.5 * ate + h2h_bonus * 0.5
    elif mode == "food":
        score = 1.5 * (space / 40.0) + trap_pen + (1.8 + 2.5 * hunger) * (1.0 - min_food / 16.0) + 1.2 * ate + h2h_bonus * 0.6
    else:
        score = (
            2.2 * vor_diff
            + 1.6 * (space / 40.0)
            + trap_pen
            + h2h_bonus
            + (0.7 + 2.4 * hunger) * (1.0 - min_food / 16.0)
            + (0.9 + 1.5 * hunger) * ate
            + 0.35 * center
        )

    feat12 = [
        math.tanh(vor_diff),
        space / 65.0,
        1.0 if space < my_len else 0.0,
        math.tanh(h2h_bonus / 2.0),
        1.0 - min_food / 20.0,
        ate,
        me["health"] / 100.0,
        op["health"] / 100.0,
        math.tanh((my_len - op_len) / 5.0),
        center,
        vor_me / 60.0,
        vor_op / 60.0,
    ]
    return score, feat12


def make_bot(name: str) -> Callable:
    head = load_shared_head(name, "battlesnake") if name not in GUIDES else None

    def act(obs: dict) -> int:
        if name == "bs_random":
            me = obs["snakes"][obs["player"]]
            hx, hy = me["body"][0]
            neck = me["body"][1] if len(me["body"]) > 1 else (-1, -1)
            legal = [i for i, (dx, dy) in enumerate(DIRS) if _in_bounds(hx + dx, hy + dy) and (hx + dx, hy + dy) != neck]
            return random.Random(obs["seed"]).choice(legal) if legal else 0

        mode = "safe" if name == "bs_safe" else ("food" if name == "bs_food" else "voronoi")
        bases, extras = [], []
        for i in range(4):
            sc, f12 = _eval_move(obs, i, mode)
            bases.append(sc)
            extras.append(f12)

        if head is not None:
            me = obs["snakes"][obs["player"]]
            op = obs["snakes"][1 - obs["player"]]
            ctx6 = [
                math.tanh(obs["turn"] / 80.0),
                me["health"] / 100.0,
                op["health"] / 100.0,
                math.tanh((len(me["body"]) - len(op["body"])) / 5.0),
                len(obs["food"]) / 6.0,
                math.tanh((abs(me["body"][0][0] - op["body"][0][0]) + abs(me["body"][0][1] - op["body"][0][1])) / 10.0),
            ]
            return choose_with_leafnet(bases, extras, ctx6, head)
        return max(range(4), key=lambda i: bases[i])

    return act


def play_match(bot0, bot1, seed: int, record_frames: bool = True) -> dict:
    rng = random.Random(seed)
    # Symmetric corner starts with seed-varied offset
    off = rng.randint(1, 2)
    s0 = {"body": [(off, off), (off, off + 1), (off, off + 2)], "health": 100}
    s1 = {"body": [(SIZE - 1 - off, SIZE - 1 - off), (SIZE - 1 - off, SIZE - 2 - off), (SIZE - 1 - off, SIZE - 3 - off)], "health": 100}
    food = [(5, 5)]
    while len(food) < 4:
        fx, fy = rng.randrange(SIZE), rng.randrange(SIZE)
        if (fx, fy) not in s0["body"] and (fx, fy) not in s1["body"] and (fx, fy) not in food:
            food.append((fx, fy))

    times = [[], []]
    frames = []
    if record_frames:
        frames.append({"turn": 0, "s0": [list(p) for p in s0["body"]], "s1": [list(p) for p in s1["body"]], "h": [100, 100], "food": [list(p) for p in food]})

    winner = None
    reason = "turn_limit"
    for turn in range(1, 220):
        obs0 = {"player": 0, "turn": turn, "snakes": [s0, s1], "food": food, "seed": seed * 131 + turn}
        obs1 = {"player": 1, "turn": turn, "snakes": [s0, s1], "food": food, "seed": seed * 137 + turn}
        t0 = time.perf_counter()
        m0 = int(bot0(obs0)) % 4
        times[0].append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        m1 = int(bot1(obs1)) % 4
        times[1].append((time.perf_counter() - t1) * 1000.0)

        # Simultaneous step
        new_heads = []
        for s, m in ((s0, m0), (s1, m1)):
            dx, dy = DIRS[m]
            nh = (s["body"][0][0] + dx, s["body"][0][1] + dy)
            new_heads.append(nh)
            s["body"].insert(0, nh)
            s["health"] -= 1
            if nh in food:
                s["health"] = 100
            else:
                s["body"].pop()

        # Remove eaten food
        eaten = set(new_heads) & set(food)
        if eaten:
            food = [f for f in food if f not in eaten]

        # Check eliminations
        dead = [False, False]
        for idx, s in enumerate((s0, s1)):
            hx, hy = s["body"][0]
            if not _in_bounds(hx, hy) or s["health"] <= 0:
                dead[idx] = True
            elif (hx, hy) in s["body"][1:]:
                dead[idx] = True
            elif (hx, hy) in (s1["body"][1:] if idx == 0 else s0["body"][1:]):
                dead[idx] = True

        # Head-to-head
        if new_heads[0] == new_heads[1]:
            if len(s0["body"]) > len(s1["body"]):
                dead[1] = True
            elif len(s1["body"]) > len(s0["body"]):
                dead[0] = True
            else:
                dead = [True, True]

        # Spawn food periodically
        if len(food) < 3 or (rng.random() < 0.18 and len(food) < 6):
            occ = set(s0["body"]) | set(s1["body"]) | set(food)
            empties = [(x, y) for x in range(SIZE) for y in range(SIZE) if (x, y) not in occ]
            if empties:
                food.append(rng.choice(empties))

        if record_frames:
            frames.append({
                "turn": turn, "moves": [DIR_NAMES[m0], DIR_NAMES[m1]],
                "s0": [list(p) for p in s0["body"]], "s1": [list(p) for p in s1["body"]],
                "h": [s0["health"], s1["health"]], "food": [list(p) for p in food],
            })

        if dead[0] and dead[1]:
            winner = 0.5
            reason = "double_ko"
            break
        if dead[0]:
            winner = 0.0
            reason = "p0_eliminated"
            break
        if dead[1]:
            winner = 1.0
            reason = "p1_eliminated"
            break

    if winner is None:
        if len(s0["body"]) != len(s1["body"]):
            winner = 1.0 if len(s0["body"]) > len(s1["body"]) else 0.0
        else:
            winner = 0.5
    return {"score": winner, "reason": reason, "times": times, "frames": frames}
