"""Open-code 3v3 Basketball Game (Rimlight-inspired) for EnterPlayer3 repo-native proof.

Mechanics:
- Full court: x in [-1, 1], y in [-0.6, 0.6]. Team 0 shoots at right hoop (x=+0.92, y=0); Team 1 shoots at left hoop (x=-0.92, y=0).
- 3 players per team with ball possession, passing to open teammates, driving to the rim,
  2-point & 3-point shots (accuracy depends on distance + defender contest), steals, blocks, and rebounds.
- First team to 11 points wins (2 pts inside arc, 3 pts outside arc).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable

ACTIONS = (
    "drive_rim",      # 0: with ball -> drive toward hoop; off-ball -> cut to hoop
    "shoot",          # 1: attempt 2pt or 3pt shot (requires ball)
    "pass_teammate",  # 2: pass to most open teammate (requires ball)
    "space_3pt",      # 3: move to open 3-point wing spot
    "guard_ball",     # 4: defend the ball handler
    "steal_contest",  # 5: attempt steal / contest shot on ball handler
    "crash_boards",   # 6: position near hoop for rebound / rim protection
)


@dataclass
class Player:
    pid: int
    team: int
    x: float
    y: float
    stamina: float = 1.0


@dataclass
class CourtState:
    players: list[Player]
    ball_x: float = 0.0
    ball_y: float = 0.0
    carrier: int | None = 0  # pid holding ball, or None if loose
    score: list[int] = field(default_factory=lambda: [0, 0])
    last_event: str = "Tip-off!"
    tick: int = 0
    max_ticks: int = 220
    shot_clock: int = 24
    rng: random.Random = field(default_factory=lambda: random.Random(0))


def new_game(seed: int = 0) -> CourtState:
    rng = random.Random(seed)
    players = []
    for team in (0, 1):
        sx = -0.35 if team == 0 else 0.35
        for i, sy in enumerate((-0.34, 0.0, 0.34)):
            players.append(Player(pid=team * 3 + i, team=team, x=sx + rng.uniform(-0.04, 0.04), y=sy))
    carrier = 1 if seed % 2 == 0 else 4
    return CourtState(players=players, ball_x=players[carrier].x, ball_y=players[carrier].y, carrier=carrier, rng=rng)


def _hoop(team: int) -> tuple[float, float]:
    return (0.92, 0.0) if team == 0 else (-0.92, 0.0)


def _move(p: Player, tx: float, ty: float, speed: float) -> None:
    dx, dy = tx - p.x, ty - p.y
    d = math.hypot(dx, dy)
    if d > 1e-5:
        step = min(speed, d)
        p.x = max(-0.94, min(0.94, p.x + (dx / d) * step))
        p.y = max(-0.56, min(0.56, p.y + (dy / d) * step))


def _nearest_defender_dist(st: CourtState, p: Player) -> float:
    return min(math.hypot(o.x - p.x, o.y - p.y) for o in st.players if o.team != p.team)


def _best_teammate(st: CourtState, p: Player) -> Player:
    hx, hy = _hoop(p.team)
    mates = [o for o in st.players if o.team == p.team and o.pid != p.pid]
    return max(mates, key=lambda m: _nearest_defender_dist(st, m) - 0.5 * math.hypot(hx - m.x, hy - m.y))


def _reset_after_score(st: CourtState, scoring_team: int) -> None:
    inb_team = 1 - scoring_team
    for p in st.players:
        sx = -0.42 if p.team == 0 else 0.42
        p.x = sx + st.rng.uniform(-0.05, 0.05)
        p.y = (-0.34, 0.0, 0.34)[p.pid % 3]
    st.carrier = inb_team * 3 + 1
    st.ball_x = st.players[st.carrier].x
    st.ball_y = st.players[st.carrier].y
    st.shot_clock = 24


def step_game(st: CourtState, actions: list[int]) -> None:
    st.tick += 1
    st.shot_clock -= 1
    st.last_event = ""

    # Shot clock violation -> turnover
    if st.shot_clock <= 0 and st.carrier is not None:
        old_team = st.players[st.carrier].team
        st.carrier = (1 - old_team) * 3 + 1
        st.shot_clock = 24
        st.last_event = "Shot clock turnover!"

    for p, act in zip(st.players, actions):
        hx, hy = _hoop(p.team)
        own_hx, own_hy = _hoop(1 - p.team)
        has_ball = st.carrier == p.pid
        offense = st.carrier is not None and st.players[st.carrier].team == p.team
        bh = st.players[st.carrier] if st.carrier is not None else None

        if act == 0:  # drive_rim
            _move(p, hx - (0.08 if p.team == 0 else -0.08), hy, 0.095 if has_ball else 0.105)
        elif act == 1 and has_ball:  # shoot
            d_hoop = math.hypot(hx - p.x, hy - p.y)
            d_def = _nearest_defender_dist(st, p)
            is_three = d_hoop > 0.58
            pts = 3 if is_three else 2
            # Realistic shot probability: layups high %, contested 3s lower %
            base_prob = 0.72 if d_hoop < 0.25 else (0.50 if not is_three else 0.38)
            contest_pen = max(0.0, 0.28 - d_def) * 0.95
            prob = max(0.08, min(0.88, base_prob - contest_pen))
            if st.rng.random() < prob:
                st.score[p.team] += pts
                st.last_event = f"{'P3' if p.team == 0 else 'BOT'} drains a {pts}PT!"
                _reset_after_score(st, p.team)
                return
            else:
                # Rebound battle near hoop!
                rebounder = min(
                    st.players,
                    key=lambda o: math.hypot(hx - o.x, hy - o.y) + st.rng.uniform(0.0, 0.14),
                )
                st.carrier = rebounder.pid
                st.shot_clock = 24
                st.last_event = f"Miss! Rebound by {'P3' if rebounder.team == 0 else 'BOT'}"
                return
        elif act == 2 and has_ball:  # pass_teammate
            mate = _best_teammate(st, p)
            st.carrier = mate.pid
            st.last_event = f"{'P3' if p.team == 0 else 'BOT'} crisp pass!"
        elif act == 3:  # space_3pt
            wing_y = -0.46 if p.pid % 3 == 0 else (0.46 if p.pid % 3 == 2 else 0.0)
            wing_x = 0.36 if p.team == 0 else -0.36
            _move(p, wing_x, wing_y, 0.10)
        elif act == 4:  # guard_ball
            if bh is not None and not offense:
                _move(p, 0.75 * bh.x + 0.25 * own_hx, 0.75 * bh.y + 0.25 * own_hy, 0.105)
            else:
                _move(p, hx * 0.4, p.y, 0.08)
        elif act == 5:  # steal_contest
            if bh is not None and not offense:
                _move(p, bh.x, bh.y, 0.105)
                if math.hypot(bh.x - p.x, bh.y - p.y) < 0.16 and st.rng.random() < 0.24:
                    st.carrier = p.pid
                    st.shot_clock = 24
                    st.last_event = f"{'P3' if p.team == 0 else 'BOT'} STEAL!"
                    return
        elif act == 6:  # crash_boards
            target_x = (hx * 0.84) if offense else (own_hx * 0.84)
            _move(p, target_x, 0.0, 0.095)

    if st.carrier is not None:
        st.ball_x = st.players[st.carrier].x
        st.ball_y = st.players[st.carrier].y


def extract_features(st: CourtState, pid: int) -> tuple[list[float], list[list[float]], list[float]]:
    p = st.players[pid]
    hx, hy = _hoop(p.team)
    has_ball = st.carrier == pid
    offense = st.carrier is not None and st.players[st.carrier].team == p.team
    d_hoop = math.hypot(hx - p.x, hy - p.y)
    d_def = _nearest_defender_dist(st, p)
    bh = st.players[st.carrier] if st.carrier is not None else p
    d_bh = math.hypot(bh.x - p.x, bh.y - p.y)

    ctx6 = [
        st.tick / float(st.max_ticks),
        (st.score[p.team] - st.score[1 - p.team]) / 11.0,
        1.0 if has_ball else (0.5 if offense else -1.0),
        1.0 - min(1.8, d_hoop) / 1.8,
        min(1.0, d_def),
        st.shot_clock / 24.0,
    ]
    # Minimal legality gating (cannot shoot/pass without the ball; zero basketball strategy rules!)
    bases = [
        0.0,
        0.0 if has_ball else -2.5,
        0.0 if has_ball else -2.5,
        0.0,
        0.0 if not offense else -1.5,
        0.0 if not offense else -1.5,
        0.0,
    ]
    extras = []
    for a in range(len(ACTIONS)):
        extras.append([
            1.0 if a == 0 else 0.0,
            1.0 if a == 1 else 0.0,
            1.0 if a == 2 else 0.0,
            1.0 if a == 3 else 0.0,
            1.0 if a == 4 else 0.0,
            1.0 if a == 5 else 0.0,
            1.0 if a == 6 else 0.0,
            1.0 if has_ball else -1.0,
            1.0 if offense else -1.0,
            1.0 - min(1.8, d_hoop) / 1.8,
            min(1.0, d_def),
            1.0 - min(1.8, d_bh) / 1.8,
        ])
    return bases, extras, ctx6


def heuristic_policy(st: CourtState, pid: int) -> int:
    """Built-in 3v3 basketball heuristic opponent."""
    p = st.players[pid]
    hx, hy = _hoop(p.team)
    has_ball = st.carrier == pid
    offense = st.carrier is not None and st.players[st.carrier].team == p.team
    d_hoop = math.hypot(hx - p.x, hy - p.y)
    d_def = _nearest_defender_dist(st, p)

    if has_ball:
        if d_hoop < 0.28 or (d_hoop < 0.72 and d_def > 0.26) or st.shot_clock <= 3:
            return 1  # shoot
        if d_def < 0.17:
            return 2  # pass
        return 0  # drive
    if offense:
        return 6 if pid % 3 == 1 else 3  # 1 crash boards, 2 space 3pt
    # Defense
    bh = st.players[st.carrier] if st.carrier is not None else p
    if math.hypot(bh.x - p.x, bh.y - p.y) < 0.22:
        return 5  # steal/contest
    return 4 if pid % 3 != 1 else 6  # guard ball / protect rim


def play_full_game(pol0: Callable[[CourtState, int], int], pol1: Callable[[CourtState, int], int], seed: int = 0) -> dict:
    st = new_game(seed)
    while st.tick < st.max_ticks and max(st.score) < 11:
        acts = [pol0(st, p.pid) if p.team == 0 else pol1(st, p.pid) for p in st.players]
        step_game(st, acts)
    sc = 1.0 if st.score[0] > st.score[1] else (0.0 if st.score[1] > st.score[0] else 0.5)
    return {"score": sc, "points": list(st.score), "ticks": st.tick}
