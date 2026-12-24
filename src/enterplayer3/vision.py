"""Lightweight pure-NumPy visual frame encoder for real-time black-box browser/canvas games.

Converts any 16x16 RGB frame (from a <canvas> or screenshot) into EnterPlayer3's uniform
(bases, extras[12], ctx6[6]) action-menu contract over 12 universal real-time macro-actions
with zero PyTorch/GPU/Pillow dependencies (<1 ms per frame on CPU).
"""
from __future__ import annotations

import math
import struct
import zlib
import numpy as np

# Universal 12-action real-time control palette (WASD movement + mouse/ability actions)
MACRO_ACTIONS: tuple[dict, ...] = (
    {"name": "move_n", "keys": ["w"], "dir": (0.0, -1.0)},
    {"name": "move_ne", "keys": ["w", "d"], "dir": (0.707, -0.707)},
    {"name": "move_e", "keys": ["d"], "dir": (1.0, 0.0)},
    {"name": "move_se", "keys": ["s", "d"], "dir": (0.707, 0.707)},
    {"name": "move_s", "keys": ["s"], "dir": (0.0, 1.0)},
    {"name": "move_sw", "keys": ["s", "a"], "dir": (-0.707, 0.707)},
    {"name": "move_w", "keys": ["a"], "dir": (-1.0, 0.0)},
    {"name": "move_nw", "keys": ["w", "a"], "dir": (-0.707, -0.707)},
    {"name": "attack_lmb", "keys": ["w"], "click": "left", "dir": (0.0, 0.0)},
    {"name": "ability_q", "keys": ["q"], "dir": (0.0, 0.0)},
    {"name": "ability_space", "keys": ["Space"], "dir": (0.0, 0.0)},
    {"name": "ability_e", "keys": ["e"], "dir": (0.0, 0.0)},
)


def decode_png_rgb_16x16(png_bytes: bytes) -> np.ndarray:
    """Minimal pure-Python/NumPy PNG decoder returning a downsampled (16, 16, 3) float32 array in [0, 1]."""
    if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return np.zeros((16, 16, 3), dtype=np.float32)
    pos = 8
    width = height = 0
    bit_depth = color_type = 0
    idat = bytearray()
    while pos < len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        chunk = png_bytes[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", chunk[:10])
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    if width <= 0 or height <= 0 or bit_depth != 8 or color_type not in (2, 6):
        return np.zeros((16, 16, 3), dtype=np.float32)

    bpp = 3 if color_type == 2 else 4
    stride = width * bpp
    raw = zlib.decompress(bytes(idat))
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(height, stride + 1)
    # Fast nearest-neighbor row/col sampling on 16x16 grid after unfiltering rows we need
    out = np.zeros((height, stride), dtype=np.uint8)
    for y in range(height):
        ft = int(buf[y, 0])
        row = buf[y, 1:].astype(np.int32)
        prev = out[y - 1].astype(np.int32) if y > 0 else np.zeros(stride, dtype=np.int32)
        if ft == 0:
            cur = row
        elif ft == 1:
            cur = row.copy()
            for x in range(bpp, stride):
                cur[x] = (cur[x] + cur[x - bpp]) & 255
        elif ft == 2:
            cur = (row + prev) & 255
        elif ft == 3:
            cur = row.copy()
            for x in range(stride):
                a = cur[x - bpp] if x >= bpp else 0
                cur[x] = (cur[x] + ((a + prev[x]) >> 1)) & 255
        elif ft == 4:
            cur = row.copy()
            for x in range(stride):
                a = cur[x - bpp] if x >= bpp else 0
                b = prev[x]
                c = prev[x - bpp] if x >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[x] = (cur[x] + pr) & 255
        else:
            cur = row
        out[y] = cur.astype(np.uint8)

    img = out.reshape(height, width, bpp)[:, :, :3]
    ys = np.linspace(0, height - 1, 16).astype(int)
    xs = np.linspace(0, width - 1, 16).astype(int)
    return img[np.ix_(ys, xs)].astype(np.float32) / 255.0


class FrameEncoder:
    """Stateful visual encoder tracking frame-to-frame motion and salient target centroid."""

    def __init__(self) -> None:
        self.prev: np.ndarray | None = None
        self.tick: int = 0
        self.cooldowns: dict[int, int] = {}

    def encode(self, frame_16x16x3: np.ndarray) -> tuple[list[float], list[list[float]], list[float], tuple[float, float], float]:
        """Return (bases[12], extras[12][12], ctx6[6], aim_norm_xy, mean_motion)."""
        self.tick += 1
        rgb = np.asarray(frame_16x16x3, dtype=np.float32)
        if rgb.shape != (16, 16, 3):
            rgb = np.zeros((16, 16, 3), dtype=np.float32)

        luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        sat = rgb.max(axis=2) - rgb.min(axis=2)
        motion = np.abs(rgb - self.prev).mean(axis=2) if self.prev is not None else np.zeros((16, 16), dtype=np.float32)
        self.prev = rgb.copy()

        # Salience map combines motion + colorful/bright objects (enemies, objectives, moon, ball)
        sal = 0.55 * motion + 0.30 * sat + 0.15 * np.maximum(0.0, luma - float(luma.mean()))
        ys, xs = np.mgrid[0:16, 0:16]
        nx = (xs - 7.5) / 7.5  # [-1, 1]
        ny = (ys - 7.5) / 7.5  # [-1, 1]
        sal_sum = float(sal.sum())
        if sal_sum > 1e-4:
            tx = float((sal * nx).sum() / sal_sum)
            ty = float((sal * ny).sum() / sal_sum)
        else:
            tx, ty = 0.0, 0.0
        dist = math.hypot(tx, ty)
        mean_motion = float(motion.mean())
        center_act = float(sal[5:11, 5:11].mean())
        lr_bal = float(sal[:, 8:].mean() - sal[:, :8].mean())
        ud_bal = float(sal[8:, :].mean() - sal[:8, :].mean())

        ctx6 = [
            math.tanh(self.tick / 120.0),
            math.tanh(mean_motion * 8.0),
            float(np.clip(dist, 0.0, 1.0)),
            math.tanh(center_act * 6.0),
            float(np.clip(lr_bal * 5.0, -1.0, 1.0)),
            float(np.clip(ud_bal * 5.0, -1.0, 1.0)),
        ]

        bases: list[float] = []
        extras: list[list[float]] = []
        for idx, act in enumerate(MACRO_ACTIONS):
            dx, dy = act["dir"]
            align = (dx * tx + dy * ty) / max(0.25, dist) if (dx != 0.0 or dy != 0.0) else 0.0
            cd = max(0, self.cooldowns.get(idx, 0) - self.tick)
            is_move = 1.0 if (dx != 0.0 or dy != 0.0) else 0.0
            is_attack = 1.0 if act.get("click") else 0.0
            is_ability = 1.0 if (not is_move and not is_attack) else 0.0

            if is_move:
                base = 0.65 * align + 0.15 * dist - 0.10 * (1.0 - mean_motion * 4.0)
            elif is_attack:
                base = 0.70 * (1.0 - dist) + 0.40 * center_act
            else:
                base = (0.55 * center_act + 0.25 * mean_motion * 4.0) if cd == 0 else -1.2

            bases.append(float(base))
            extras.append([
                float(align), float(dx), float(dy), float(tx), float(ty), float(dist),
                float(is_move), float(is_attack), float(is_ability),
                float(mean_motion * 5.0), float(center_act * 4.0), 1.0 if cd == 0 else -1.0,
            ])

        return bases, extras, ctx6, (tx, ty), mean_motion

    def mark_used(self, action_idx: int) -> None:
        if action_idx >= 9:  # Q / Space / E short cadence cooldown
            self.cooldowns[action_idx] = self.tick + 12
