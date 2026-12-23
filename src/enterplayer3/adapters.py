"""Game adapters connecting any discrete-action game to the unified V4b GSA-MoE core."""
from __future__ import annotations

import copy
import ctypes
import math
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Callable

from enterplayer3.arch.gsa_moe import GSAMoEAgent
from enterplayer3.games import backgammon, battlesnake, gwent, hanabi, othello, splendor

NATIVE_DIR = Path(__file__).resolve().parent / "native"
_OTH_LIB: ctypes.CDLL | None = None
_OTH_TRIED = False


def get_othello_native() -> ctypes.CDLL | None:
    """Auto-compile and load the 4.6 KB C++17 Othello bitboard engine (with pure-Python fallback)."""
    global _OTH_LIB, _OTH_TRIED
    if _OTH_TRIED:
        return _OTH_LIB
    _OTH_TRIED = True
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    lib_path = NATIVE_DIR / f"othello_fast{ext}"
    src_path = NATIVE_DIR / "othello_fast.cpp"
    if not lib_path.exists() and src_path.exists():
        compiler = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
        if compiler:
            flags = ["-O3", "-std=c++17", "-shared", "-fPIC", str(src_path), "-o", str(lib_path)]
            try:
                subprocess.run([compiler, *flags], check=True, capture_output=True, timeout=30)
            except Exception:
                return None
    if lib_path.exists():
        try:
            lib = ctypes.CDLL(str(lib_path))
            lib.othello_search_child.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_int]
            lib.othello_search_child.restype = ctypes.c_double
            _OTH_LIB = lib
        except Exception:
            _OTH_LIB = None
    return _OTH_LIB


def board_to_bb(board: list[int], color: int) -> tuple[int, int]:
    me = op = 0
    for i, v in enumerate(board):
        if v == color:
            me |= 1 << i
        elif v == -color:
            op |= 1 << i
    return me, op


def make_gsa_bot(agent: GSAMoEAgent, game: str, budget_ms: float = 16.0) -> Callable:
    """Wrap a unified GSAMoEAgent with the thin adapter for `game`."""
    if game == "othello":
        native = get_othello_native()

        def act_othello(obs: dict) -> int:
            board, color, moves = obs["board"], obs["color"], obs["moves"]
            if len(moves) == 1:
                return 0
            me_bb, op_bb = board_to_bb(board, color)
            bases, extras = [], []
            for sq, fl in moves:
                sc, f12 = othello.eval_board(othello.apply_move(board, sq, fl, color), color)
                bases.append(sc)
                extras.append(f12)
            empties = board.count(0)
            ctx6 = [
                1.0 - empties / 60.0, math.tanh(len(moves) / 10.0),
                (board.count(color) - board.count(-color)) / 32.0,
                sum(1 for c in othello.CORNERS if board[c] == color) / 4.0,
                sum(1 for c in othello.CORNERS if board[c] == -color) / 4.0,
                1.0 if empties % 2 == 1 else -1.0,
            ]

            def reply_fn(idx: int, sim_i: int) -> float:
                if native is not None:
                    sq = moves[idx][0]
                    depth = 8 if empties <= 12 else (6 if sim_i >= 1 else 5)
                    v = float(native.othello_search_child(me_bb, op_bb, sq, depth))
                    return math.tanh(v / 8.0)
                sq, fl = moves[idx]
                nb = othello.apply_move(board, sq, fl, color)
                return math.tanh(othello.eval_board(nb, color)[0] / 4.0)

            chosen, _, _ = agent.choose(bases, extras, ctx6, reply_fn, budget_ms=budget_ms, top_k=12)
            return chosen

        return act_othello

    if game == "backgammon":
        dice_21 = backgammon.DICE_21

        def act_bg(obs: dict):
            p = obs["player"]
            pts, bar, off = obs["points"], obs["bar"], obs["off"]
            if obs["phase"] == "cube_offer":
                sc, _ = backgammon.eval_position(pts, bar, off, p, "prime")
                wp = 1.0 / (1.0 + math.exp(-sc))
                return 0.65 <= wp <= 0.88 and obs["cube"] < 8
            if obs["phase"] == "cube_response":
                sc, _ = backgammon.eval_position(pts, bar, off, p, "prime")
                wp = 1.0 / (1.0 + math.exp(-sc))
                return wp >= 0.24
            turns = obs["turns"]
            if len(turns) == 1:
                return 0
            bases, extras = [], []
            for _, np_, nb, no in turns:
                sc, f12 = backgammon.eval_position(np_, nb, no, p, "prime")
                bases.append(sc)
                extras.append(f12)
            ctx6 = [
                math.tanh(obs["turn"] / 40.0), math.log2(obs["cube"]) / 3.0,
                1.0 if obs["cube_owner"] == p else (-1.0 if obs["cube_owner"] == 1 - p else 0.0),
                off[p] / 15.0, off[1 - p] / 15.0, 1.0 if backgammon._can_bear_off(pts, bar, p) else 0.0,
            ]

            def reply_fn(idx: int, sim_i: int) -> float:
                _, np_, nb, no = turns[idx]
                if no[p] == 15:
                    return 1.0
                sl = dice_21[sim_i % 3 :: 3]
                ev_sum = w_sum = 0.0
                for d1, d2, wt in sl:
                    ot = backgammon.legal_turns(np_, nb, no, 1 - p, d1, d2)
                    worst = min(backgammon.eval_position(op, ob, oo, p, "prime")[0] for _, op, ob, oo in ot[:6])
                    ev_sum += wt * worst
                    w_sum += wt
                return math.tanh((ev_sum / max(1e-6, w_sum)) / 4.0)

            chosen, _, _ = agent.choose(bases, extras, ctx6, reply_fn, budget_ms=min(budget_ms, 14.0), top_k=5)
            return chosen

        return act_bg

    if game == "battlesnake":
        def act_snake(obs: dict) -> int:
            bases, extras = [], []
            for i in range(4):
                sc, f12 = battlesnake._eval_move(obs, i, "voronoi")
                bases.append(sc)
                extras.append(f12)
            me = obs["snakes"][obs["player"]]
            op = obs["snakes"][1 - obs["player"]]
            ctx6 = [
                math.tanh(obs["turn"] / 80.0), me["health"] / 100.0, op["health"] / 100.0,
                math.tanh((len(me["body"]) - len(op["body"])) / 5.0), len(obs["food"]) / 6.0,
                math.tanh((abs(me["body"][0][0] - op["body"][0][0]) + abs(me["body"][0][1] - op["body"][0][1])) / 10.0),
            ]

            def reply_fn(idx: int, sim_i: int) -> float:
                if bases[idx] <= -50.0:
                    return -1.0
                dx, dy = battlesnake.DIRS[idx]
                nh0 = (me["body"][0][0] + dx, me["body"][0][1] + dy)
                op_obs = dict(obs, player=1 - obs["player"])
                worst = 1e9
                for od in range(4):
                    osc, _ = battlesnake._eval_move(op_obs, od, "voronoi")
                    if osc <= -50.0:
                        continue
                    odx, ody = battlesnake.DIRS[od]
                    nh1 = (op["body"][0][0] + odx, op["body"][0][1] + ody)
                    if nh0 == nh1:
                        v = 0.9 if len(me["body"]) > len(op["body"]) else (-0.95 if len(me["body"]) < len(op["body"]) else -0.4)
                    else:
                        new_me = {"body": [nh0] + me["body"][:-1], "health": 100 if nh0 in obs["food"] else me["health"] - 1}
                        new_op = {"body": [nh1] + op["body"][:-1], "health": 100 if nh1 in obs["food"] else op["health"] - 1}
                        blocked = set(new_me["body"]) | set(new_op["body"])
                        v_me, v_op = battlesnake._voronoi(nh0, nh1, blocked, len(new_me["body"]), len(new_op["body"]))
                        sp = battlesnake._flood_fill(nh0, blocked - {nh0}, limit=50)
                        v = math.tanh(((v_me - v_op) / 18.0) + (0.6 if sp >= len(new_me["body"]) else -2.5))
                    if v < worst:
                        worst = v
                return math.tanh(bases[idx] / 3.0) if worst > 1e8 else worst

            chosen, _, _ = agent.choose(bases, extras, ctx6, reply_fn, budget_ms=min(budget_ms, 10.0), top_k=4)
            return chosen

        return act_snake

    if game == "splendor":
        def act_splendor(obs: dict) -> int:
            state, p, acts = obs["state"], obs["player"], obs["actions"]
            if len(acts) == 1:
                return 0
            bases, extras = [], []
            for a in acts:
                sc, f12 = splendor._score_action(state, p, a, "planner")
                bases.append(sc)
                extras.append(f12)
            pl, op = state["players"][p], state["players"][1 - p]
            ctx6 = [
                (pl["pts"] - op["pts"]) / 10.0, max(pl["pts"], op["pts"]) / 15.0,
                (sum(pl["bonuses"]) - sum(op["bonuses"])) / 8.0, sum(pl["gems"]) / 10.0,
                len(pl["reserved"]) / 3.0, len(state["nobles"]) / 3.0,
            ]

            def reply_fn(idx: int, sim_i: int) -> float:
                st = copy.deepcopy(state)
                splendor._apply_action(st, p, acts[idx])
                if st["players"][p]["pts"] >= 15:
                    return 1.0
                op_acts = splendor.legal_actions(st, 1 - p)
                op_best = max(op_acts, key=lambda a: splendor._score_action(st, 1 - p, a, "planner")[0])
                splendor._apply_action(st, 1 - p, op_best)
                my_pl, op_pl = st["players"][p], st["players"][1 - p]
                v = (
                    (my_pl["pts"] - op_pl["pts"]) * 0.45
                    + (sum(my_pl["bonuses"]) - sum(op_pl["bonuses"])) * 0.28
                    + (sum(my_pl["gems"]) - sum(op_pl["gems"])) * 0.08
                )
                return math.tanh(v / 3.0)

            chosen, _, _ = agent.choose(bases, extras, ctx6, reply_fn, budget_ms=min(budget_ms, 12.0), top_k=6)
            return chosen

        return act_splendor

    if game == "gwent":
        def act_gwent(obs: dict) -> int:
            state, p = obs["state"], obs["player"]
            hand = state["hands"][p]
            acts = [-1] + list(range(len(hand)))
            if len(acts) == 1:
                return -1
            bases, extras = [], []
            for a in acts:
                sc, f12 = gwent._score_action(state, p, a, "bleed")
                bases.append(sc)
                extras.append(f12)
            opp = 1 - p
            ctx6 = [
                state["round"] / 3.0,
                math.tanh((gwent.total_power(state, p) - gwent.total_power(state, opp)) / 15.0),
                (len(hand) - len(state["hands"][opp])) / 5.0,
                float(state["crowns"][p] - state["crowns"][opp]),
                1.0 if state["passed"][opp] else 0.0, len(hand) / 10.0,
            ]

            def reply_fn(idx: int, sim_i: int) -> float:
                a = acts[idx]
                base_v = math.tanh(bases[idx] / 10.0)
                st = copy.deepcopy(state)
                if a == -1:
                    st["passed"][p] = True
                else:
                    gwent._apply_card(st, p, a)
                if not st["passed"][opp]:
                    op_acts = [-1] + list(range(len(st["hands"][opp])))
                    oa = max(op_acts, key=lambda x: gwent._score_action(st, opp, x, "bleed")[0])
                    if oa == -1:
                        st["passed"][opp] = True
                    else:
                        gwent._apply_card(st, opp, oa)
                pw_diff = gwent.total_power(st, p) - gwent.total_power(st, opp)
                card_adv = len(st["hands"][p]) - len(st["hands"][opp])
                crown_diff = st["crowns"][p] - st["crowns"][opp]
                if a == -1 and st["crowns"][opp] == 1 and pw_diff <= 0:
                    return -1.0
                if a == -1 and not state["passed"][opp] and pw_diff < 10 and len(hand) >= 6:
                    return -0.65
                sim_v = math.tanh((crown_diff * 2.4 + pw_diff * 0.14 + card_adv * 0.35) / 3.0)
                return 0.55 * base_v + 0.45 * sim_v

            chosen, _, _ = agent.choose(bases, extras, ctx6, reply_fn, budget_ms=10.0, top_k=8)
            return acts[chosen]

        return act_gwent

    if game == "hanabi":
        def act_hanabi(obs: dict) -> int:
            state, p, acts = obs["state"], obs["player"], obs["actions"]
            if len(acts) == 1:
                return 0
            bases, extras = [], []
            for a in acts:
                sc, f12 = hanabi._score_action(state, p, a, "smartbot")
                bases.append(sc)
                extras.append(f12)
            ctx6 = [
                state["info"] / 8.0, state["fuses"] / 3.0, sum(state["fireworks"]) / 25.0,
                len(state["deck"]) / 40.0, len(state["discard"]) / 25.0,
                1.0 if state["final_turns"] is not None else 0.0,
            ]

            def reply_fn(idx: int, sim_i: int) -> float:
                return math.tanh(bases[idx] / 3.0)

            chosen, _, _ = agent.choose(bases, extras, ctx6, reply_fn, budget_ms=8.0, top_k=6)
            return chosen

        return act_hanabi

    raise ValueError(f"Unsupported game: {game}")
