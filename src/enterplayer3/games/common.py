"""Shared 32-feature game-agnostic action menu builder for EnterPlayer3."""
from __future__ import annotations

import math
import numpy as np

WIDTH = 32
EXTRA_WIDTH = 12


def load_shared_head(name: str, game: str | None = None) -> dict:
    """Stub for compatibility with legacy baseline hooks inside bundled game engines."""
    return {}


def choose_with_leafnet(bases: list[float], extras: list[list[float]], ctx6: list[float], head: dict) -> int:
    """Fallback greedy chooser when no neural head is attached."""
    return int(np.argmax(np.asarray(bases, dtype=np.float64)))


def build_action_menu(bases: list[float], extras: list[list[float]], ctx6: list[float]) -> np.ndarray:
    """Builds the uniform WIDTH=32 matrix (14 relative + 6 context + 12 extra) for any game."""
    k = len(bases)
    arr = np.asarray(bases, dtype=np.float64)
    best_b = float(arr.max())
    mean_b = float(arr.mean())
    std_b = float(arr.std()) if k > 1 else 0.0
    order = np.argsort(-arr)
    ranks = np.empty(k, dtype=np.float64)
    ranks[order] = np.arange(k, dtype=np.float64) / max(1, k - 1)

    menu = np.zeros((k, WIDTH), dtype=np.float64)
    c6 = np.asarray(ctx6[:6], dtype=np.float64)
    for i in range(k):
        gap = arr[i] - best_b
        ex = np.asarray(extras[i][:EXTRA_WIDTH], dtype=np.float64)
        menu[i, :14] = [
            math.tanh(arr[i] / 2.0),
            math.tanh(gap / 1.5),
            math.tanh((arr[i] - mean_b) / max(0.25, std_b + 0.25)),
            1.0 - 2.0 * ranks[i],
            float(i == int(order[0])),
            float(k > 1 and i == int(order[1])),
            math.tanh(k / 10.0),
            ex[0], ex[1], ex[2], ex[3], ex[4], ex[5], ex[6],
        ]
        menu[i, 14:20] = c6
        menu[i, 20:32] = ex
    return menu
