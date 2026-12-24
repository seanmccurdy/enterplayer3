"""Open-code 3v3 Real-Time Arena Game (inspired by Moonslam) for EnterPlayer3 repo-native proof.

Mechanics:
- 2 teams of 3 heroes moving continuously in a 2D arena (x in [-1, 1], y in [-0.6, 0.6]).
- Team 0 defends x = -1.0 (attacks x = +1.0); Team 1 defends x = +1.0 (attacks x = -1.0).
- Central Moon object + Tethered Crab objective: beating the crab pulls the moon toward the enemy base.
- Cooldown abilities: Q (ranged shot), Space (moon kick/dash), E (Super shockwave).
- Win condition: First team to slam the moon into the enemy base 3 times (or lead in slams at max ticks).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable

ACTIONS = (
    "push_moon",     # 0: move to moon & push toward enemy base
    "beat_crab",     # 1: move to crab & damage it to pull moon
    "fight_enemy",   # 2: engage nearest enemy hero
    "cast_q",        # 3: ranged shot (short cooldown)
    "cast_space",    # 4: dash-kick moon (high impulse when close)
    "cast_super_e",  # 5: AoE shockwave (knocks enemies + moon, long cooldown)
    "defend_base",   # 6: body-block / clear moon away from own base
    "retreat_heal",  # 7: fall back toward own base to regenerate HP
)


@dataclass
class Hero:
    hid: int
    team: int
    x: float
    y: float
    hp: float = 100.0
    cd_q: int = 0
    cd_space: int = 0
    cd_e: int = 0
    respawn: int = 0


@dataclass
class ArenaState:
    heroes: list[Hero]
    moon_x: float = 0.0
    moon_y: float = 0.0
    moon_vx: float = 0.0
    moon_vy: float = 0.0
    crab_x: float = 0.0
    crab_y: float = 0.28
    crab_hp: float = 120.0
    slams: list[int] = field(default_factory=lambda: [0, 0])
    tick: int = 0
    max_ticks: int = 240
    rng: random.Random = field(default_factory=lambda: random.Random(0))


def new_match(seed: int = 0) -> ArenaState:
    rng = random.Random(seed)
    heroes = []
    for team in (0, 1):
        sx = -0.68 if team == 0 else 0.68
        for i, sy in enumerate((-0.30, 0.0, 0.30)):
            heroes.append(Hero(hid=team * 3 + i, team=team, x=sx + rng.uniform(-0.04, 0.04), y=sy))
    return ArenaState(heroes=heroes, crab_y=0.28 if seed % 2 == 0 else -0.28, rng=rng)


def _move_toward(h: Hero, tx: float, ty: float, speed: float) -> None:
    dx, dy = tx - h.x, ty - h.y
    d = math.hypot(dx, dy)
    if d > 1e-5:
        step = min(speed, d)
        h.x = max(-0.96, min(0.96, h.x + (dx / d) * step))
        h.y = max(-0.56, min(0.56, h.y + (dy / d) * step))


def _nearest_enemy(state: ArenaState, h: Hero) -> tuple[Hero | None, float]:
    best, best_d = None, 1e9
    for o in state.heroes:
        if o.team != h.team and o.respawn == 0:
            d = math.hypot(o.x - h.x, o.y - h.y)
            if d < best_d:
                best, best_d = o, d
    return best, best_d


def step_match(state: ArenaState, actions: list[int]) -> None:
    state.tick += 1
    for h, act in zip(state.heroes, actions):
        if h.respawn > 0:
            h.respawn -= 1
            if h.respawn == 0:
                h.hp = 100.0
                h.x = -0.75 if h.team == 0 else 0.75
                h.y = state.rng.uniform(-0.25, 0.25)
            continue

        h.cd_q = max(0, h.cd_q - 1)
        h.cd_space = max(0, h.cd_space - 1)
        h.cd_e = max(0, h.cd_e - 1)
        dir_x = 1.0 if h.team == 0 else -1.0
        own_x = -0.88 if h.team == 0 else 0.88
        d_moon = math.hypot(state.moon_x - h.x, state.moon_y - h.y)
        d_crab = math.hypot(state.crab_x - h.x, state.crab_y - h.y)
        enemy, d_enemy = _nearest_enemy(state, h)

        if act == 0:  # push_moon
            _move_toward(h, state.moon_x - 0.05 * dir_x, state.moon_y, 0.075)
            if d_moon < 0.22:
                state.moon_vx += 0.022 * dir_x
                state.moon_vy += (state.moon_y - h.y) * 0.02
        elif act == 1:  # beat_crab
            _move_toward(h, state.crab_x, state.crab_y, 0.075)
            if d_crab < 0.24 and state.crab_hp > 0:
                state.crab_hp -= 16.0
                if state.crab_hp <= 0:
                    # Killing crab pulls the moon strongly toward enemy base!
                    state.moon_vx += 0.14 * dir_x
                    state.crab_hp = 120.0
                    state.crab_y = -state.crab_y
        elif act == 2:  # fight_enemy
            if enemy is not None:
                _move_toward(h, enemy.x, enemy.y, 0.08)
                if d_enemy < 0.22:
                    enemy.hp -= 18.0
        elif act == 3:  # cast_q (ranged shot)
            _move_toward(h, state.moon_x, state.moon_y, 0.045)
            if h.cd_q == 0:
                h.cd_q = 8
                if enemy is not None and d_enemy < 0.55:
                    enemy.hp -= 22.0
                if d_moon < 0.50:
                    state.moon_vx += 0.028 * dir_x
        elif act == 4:  # cast_space (moon dash-kick)
            _move_toward(h, state.moon_x, state.moon_y, 0.13)
            if h.cd_space == 0:
                h.cd_space = 12
                if math.hypot(state.moon_x - h.x, state.moon_y - h.y) < 0.26:
                    state.moon_vx += 0.085 * dir_x
        elif act == 5:  # cast_super_e (AoE shockwave)
            if h.cd_e == 0:
                h.cd_e = 26
                if d_moon < 0.42:
                    state.moon_vx += 0.11 * dir_x
                for o in state.heroes:
                    if o.team != h.team and o.respawn == 0 and math.hypot(o.x - h.x, o.y - h.y) < 0.42:
                        o.hp -= 32.0
                        o.x = max(-0.96, min(0.96, o.x + 0.16 * dir_x))
        elif act == 6:  # defend_base
            _move_toward(h, 0.5 * (own_x + state.moon_x), state.moon_y, 0.08)
            if d_moon < 0.24:
                state.moon_vx += 0.036 * dir_x
        elif act == 7:  # retreat_heal
            _move_toward(h, own_x, h.y * 0.8, 0.085)
            h.hp = min(100.0, h.hp + 12.0)

    # Process KOs
    for h in state.heroes:
        if h.respawn == 0 and h.hp <= 0:
            h.hp = 0.0
            h.respawn = 12

    # Integrate moon physics + slam check
    state.moon_x += state.moon_vx
    state.moon_y = max(-0.52, min(0.52, state.moon_y + state.moon_vy))
    state.moon_vx *= 0.84
    state.moon_vy *= 0.84

    if state.moon_x >= 0.96:
        state.slams[0] += 1
        state.moon_x = state.moon_y = state.moon_vx = state.moon_vy = 0.0
    elif state.moon_x <= -0.96:
        state.slams[1] += 1
        state.moon_x = state.moon_y = state.moon_vx = state.moon_vy = 0.0


def extract_features(state: ArenaState, hid: int) -> tuple[list[float], list[list[float]], list[float]]:
    """Map exposed 3v3 arena game code -> EnterPlayer3 uniform (bases[8], extras[8][12], ctx6[6])."""
    h = state.heroes[hid]
    dir_x = 1.0 if h.team == 0 else -1.0
    moon_rel_x = state.moon_x * dir_x  # +1 near enemy base, -1 near own base
    d_moon = math.hypot(state.moon_x - h.x, state.moon_y - h.y)
    d_crab = math.hypot(state.crab_x - h.x, state.crab_y - h.y)
    enemy, d_enemy = _nearest_enemy(state, h)
    enemy_hp = (enemy.hp / 100.0) if enemy is not None else 1.0
    d_enemy_c = min(1.5, d_enemy) / 1.5
    alive_diff = (
        sum(1 for o in state.heroes if o.team == h.team and o.respawn == 0)
        - sum(1 for o in state.heroes if o.team != h.team and o.respawn == 0)
    ) / 3.0

    ctx6 = [
        state.tick / float(state.max_ticks),
        (state.slams[h.team] - state.slams[1 - h.team]) / 3.0,
        float(moon_rel_x),
        h.hp / 100.0,
        float(alive_diff),
        1.0 - (state.crab_hp / 120.0),
    ]

    hp_frac = h.hp / 100.0
    # Minimal legality/cooldown base signal (penalize casting an ability on cooldown; zero strategy rules!)
    bases = [
        0.0,
        0.0,
        0.0,
        0.0 if h.cd_q == 0 else -2.0,
        0.0 if h.cd_space == 0 else -2.0,
        0.0 if h.cd_e == 0 else -2.0,
        0.0,
        0.0,
    ]
    extras: list[list[float]] = []
    for a in range(len(ACTIONS)):
        # Distinct action-specific context features (zero hand-coded decision rules)
        cd_ready = (
            1.0 if (a == 3 and h.cd_q == 0) or (a == 4 and h.cd_space == 0) or (a == 5 and h.cd_e == 0)
            else (-1.0 if a in (3, 4, 5) else 0.0)
        )
        extras.append([
            1.0 if a == 0 else 0.0,
            1.0 if a == 1 else 0.0,
            1.0 if a == 2 else 0.0,
            1.0 if a == 3 else 0.0,
            1.0 if a == 4 else 0.0,
            1.0 if a == 5 else 0.0,
            1.0 if a == 6 else 0.0,
            1.0 if a == 7 else 0.0,
            cd_ready,
            1.0 - min(1.5, d_moon) / 1.5,
            hp_frac,
            float(moon_rel_x),
        ])
    return bases, extras, ctx6


def heuristic_policy(state: ArenaState, hid: int) -> int:
    """Competent built-in 3v3 arena heuristic bot (the opponent to beat)."""
    h = state.heroes[hid]
    dir_x = 1.0 if h.team == 0 else -1.0
    moon_rel_x = state.moon_x * dir_x
    d_moon = math.hypot(state.moon_x - h.x, state.moon_y - h.y)
    d_crab = math.hypot(state.crab_x - h.x, state.crab_y - h.y)
    enemy, d_enemy = _nearest_enemy(state, h)

    if h.hp < 30.0:
        return 7
    if h.cd_e == 0 and (d_moon < 0.35 or d_enemy < 0.35):
        return 5
    if h.cd_space == 0 and d_moon < 0.25:
        return 4
    if moon_rel_x < -0.45:
        return 6
    if h.cd_q == 0 and (d_enemy < 0.45 or d_moon < 0.45):
        return 3
    if hid % 3 == 1 and d_crab < 0.65:
        return 1
    if enemy is not None and d_enemy < 0.25 and enemy.hp < 45.0:
        return 2
    return 0


def play_full_match(
    policy_team0: Callable[[ArenaState, int], int],
    policy_team1: Callable[[ArenaState, int], int],
    seed: int = 0,
) -> dict:
    """Run one complete First-to-3-Slams match and return score in {0.0, 0.5, 1.0} for Team 0."""
    st = new_match(seed)
    while st.tick < st.max_ticks and max(st.slams) < 3:
        acts = [
            policy_team0(st, h.hid) if h.team == 0 else policy_team1(st, h.hid)
            for h in st.heroes
        ]
        step_match(st, acts)
    if st.slams[0] > st.slams[1]:
        sc = 1.0
    elif st.slams[1] > st.slams[0]:
        sc = 0.0
    else:
        sc = 1.0 if st.moon_x > 0.05 else (0.0 if st.moon_x < -0.05 else 0.5)
    return {"score": sc, "slams": list(st.slams), "ticks": st.tick}
