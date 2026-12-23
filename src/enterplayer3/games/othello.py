"""Official 8x8 Othello / Reversi engine, benchmark bots (up to alpha-beta), and LeafNet adapter."""
from __future__ import annotations

import math
import random
import time
from typing import Callable

from enterplayer3.games.common import choose_with_leafnet, load_shared_head

ANCHORS = ("oth_random", "oth_greedy", "oth_positional", "oth_alphabeta")

GUIDES = {
    "oth_random": "Uniform random legal 8x8 Othello moves.",
    "oth_greedy": "Immediate disc-flip maximizer (classic early-game parity trap baseline).",
    "oth_positional": "Corner, X-square/C-square, edge-stability, and mobility evaluator.",
    "oth_alphabeta": "Depth-3 alpha-beta Othello engine with mobility, corner control, and endgame disc-count switch.",
}

DIRS = (-9, -8, -7, -1, 1, 7, 8, 9)
POS_WEIGHTS = (
    120, -25,  20,  10,  10,  20, -25, 120,
    -25, -45,  -5,  -5,  -5,  -5, -45, -25,
     20,  -5,  15,   3,   3,  15,  -5,  20,
     10,  -5,   3,   3,   3,   3,  -5,  10,
     10,  -5,   3,   3,   3,   3,  -5,  10,
     20,  -5,  15,   3,   3,  15,  -5,  20,
    -25, -45,  -5,  -5,  -5,  -5, -45, -25,
    120, -25,  20,  10,  10,  20, -25, 120,
)
CORNERS = (0, 7, 56, 63)
X_SQUARES = ((9, 0), (14, 7), (49, 56), (54, 63))


def initial_board() -> list[int]:
    b = [0] * 64
    b[27] = -1
    b[28] = 1
    b[35] = 1
    b[36] = -1
    return b


def flips_for(board: list[int], sq: int, color: int) -> list[int]:
    if board[sq] != 0:
        return []
    r0, c0 = divmod(sq, 8)
    out = []
    for dr, dc in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        r, c = r0 + dr, c0 + dc
        line = []
        while 0 <= r < 8 and 0 <= c < 8:
            v = board[r * 8 + c]
            if v == -color:
                line.append(r * 8 + c)
            elif v == color:
                if line:
                    out.extend(line)
                break
            else:
                break
            r += dr
            c += dc
    return out


def legal_moves(board: list[int], color: int) -> list[tuple[int, list[int]]]:
    moves = []
    for sq in range(64):
        if board[sq] == 0:
            fl = flips_for(board, sq, color)
            if fl:
                moves.append((sq, fl))
    return moves


def apply_move(board: list[int], sq: int, fl: list[int], color: int) -> list[int]:
    nb = board[:]
    nb[sq] = color
    for idx in fl:
        nb[idx] = color
    return nb


def eval_board(board: list[int], color: int) -> tuple[float, list[float]]:
    empties = board.count(0)
    my_discs = board.count(color)
    op_discs = board.count(-color)
    if empties == 0:
        diff = my_discs - op_discs
        return (50.0 if diff > 0 else (-50.0 if diff < 0 else 0.0)), [math.tanh(diff / 10.0)] * 12

    my_mob = len(legal_moves(board, color))
    op_mob = len(legal_moves(board, -color))
    my_corners = sum(1 for c in CORNERS if board[c] == color)
    op_corners = sum(1 for c in CORNERS if board[c] == -color)
    pos = sum(POS_WEIGHTS[i] * board[i] * color for i in range(64)) / 100.0
    x_pen = 0.0
    for x, c in X_SQUARES:
        if board[c] == 0:
            if board[x] == color:
                x_pen -= 1.0
            elif board[x] == -color:
                x_pen += 1.0

    # Early game: fewer discs + high mobility + corners; endgame: disc count!
    phase = 1.0 - empties / 60.0
    disc_term = (my_discs - op_discs) / 16.0
    mob_term = (my_mob - op_mob) / 6.0
    corner_term = (my_corners - op_corners) * 2.2
    score = (
        corner_term
        + (1.4 - 0.8 * phase) * mob_term
        + (1.0 - 0.5 * phase) * pos
        + 0.7 * x_pen
        + (-0.45 + 2.2 * phase) * disc_term
    )
    feat12 = [
        math.tanh(corner_term / 4.0),
        math.tanh(mob_term / 2.0),
        math.tanh(pos / 2.0),
        math.tanh(disc_term),
        math.tanh(x_pen / 2.0),
        phase,
        my_corners / 4.0,
        op_corners / 4.0,
        min(1.0, my_mob / 12.0),
        min(1.0, op_mob / 12.0),
        my_discs / 64.0,
        op_discs / 64.0,
    ]
    return score, feat12


def _alphabeta(board: list[int], color: int, depth: int, alpha: float, beta: float, root_color: int) -> float:
    moves = legal_moves(board, color)
    if depth == 0:
        return eval_board(board, root_color)[0]
    if not moves:
        if not legal_moves(board, -color):
            diff = board.count(root_color) - board.count(-root_color)
            return 50.0 if diff > 0 else (-50.0 if diff < 0 else 0.0)
        return _alphabeta(board, -color, depth - 1, alpha, beta, root_color)

    if color == root_color:
        v = -1e9
        for sq, fl in moves:
            v = max(v, _alphabeta(apply_move(board, sq, fl, color), -color, depth - 1, alpha, beta, root_color))
            alpha = max(alpha, v)
            if beta <= alpha:
                break
        return v
    else:
        v = 1e9
        for sq, fl in moves:
            v = min(v, _alphabeta(apply_move(board, sq, fl, color), -color, depth - 1, alpha, beta, root_color))
            beta = min(beta, v)
            if beta <= alpha:
                break
        return v


def make_bot(name: str) -> Callable:
    head = load_shared_head(name, "othello") if name not in GUIDES else None

    def act(obs: dict) -> int:
        board, color, moves = obs["board"], obs["color"], obs["moves"]
        if len(moves) == 1:
            return 0
        if name == "oth_random":
            return random.Random(obs["seed"]).randrange(len(moves))
        if name == "oth_greedy":
            return max(range(len(moves)), key=lambda i: len(moves[i][1]))
        if name == "oth_alphabeta":
            best_i, best_v = 0, -1e9
            for i, (sq, fl) in enumerate(moves):
                nb = apply_move(board, sq, fl, color)
                v = _alphabeta(nb, -color, 2, -1e9, 1e9, color)
                if v > best_v:
                    best_v = v
                    best_i = i
            return best_i

        bases, extras = [], []
        for sq, fl in moves:
            nb = apply_move(board, sq, fl, color)
            sc, f12 = eval_board(nb, color)
            bases.append(sc)
            extras.append(f12)

        if head is not None:
            empties = board.count(0)
            ctx6 = [
                1.0 - empties / 60.0,
                math.tanh(len(moves) / 10.0),
                (board.count(color) - board.count(-color)) / 32.0,
                sum(1 for c in CORNERS if board[c] == color) / 4.0,
                sum(1 for c in CORNERS if board[c] == -color) / 4.0,
                1.0 if empties % 2 == 1 else -1.0,  # parity
            ]
            return choose_with_leafnet(bases, extras, ctx6, head)
        return max(range(len(bases)), key=lambda i: bases[i])

    return act


def play_match(bot0, bot1, seed: int, record_frames: bool = True) -> dict:
    """Plays 8x8 Othello with a fair randomized 4-ply opening book (from seed) so paired games diversify."""
    rng = random.Random(seed)
    board = initial_board()
    color = 1
    # 4 random opening plies to create diverse non-identical starts
    for _ in range(4):
        ms = legal_moves(board, color)
        if ms:
            sq, fl = rng.choice(ms)
            board = apply_move(board, sq, fl, color)
        color = -color

    times = [[], []]
    frames = [{"ply": 0, "board": board[:], "turn": color}] if record_frames else []
    passes = 0
    for ply in range(1, 70):
        moves = legal_moves(board, color)
        if not moves:
            passes += 1
            if passes >= 2:
                break
            color = -color
            continue
        passes = 0
        p_idx = 0 if color == 1 else 1
        bot = bot0 if p_idx == 0 else bot1
        t0 = time.perf_counter()
        idx = int(bot({"board": board, "color": color, "moves": moves, "seed": seed * 97 + ply}))
        times[p_idx].append((time.perf_counter() - t0) * 1000.0)
        if not (0 <= idx < len(moves)):
            idx = 0
        sq, fl = moves[idx]
        board = apply_move(board, sq, fl, color)
        if record_frames:
            frames.append({"ply": ply, "move": sq, "color": color, "board": board[:]})
        color = -color

    b_cnt = board.count(1)
    w_cnt = board.count(-1)
    score = 1.0 if b_cnt > w_cnt else (0.0 if b_cnt < w_cnt else 0.5)
    return {
        "score": score,
        "discs": [b_cnt, w_cnt],
        "reason": f"discs:{b_cnt}-{w_cnt}",
        "times": times,
        "frames": frames,
    }
