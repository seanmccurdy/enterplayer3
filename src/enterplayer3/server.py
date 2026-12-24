"""Zero-dependency local HTTP/JSON inference & live-learning server (`p3 serve`).

Lets ANY game repo — JavaScript/Three.js, TypeScript, Godot, Unity C#, Rust, C++ —
call EnterPlayer3's V4b GSA-MoE brain in <2 ms over localhost and learn LIVE from
episode outcomes via `POST /feedback`!

Endpoints:
  GET  /health   -> {"status": "ok", "preset": ..., "live_learn": bool, "sessions": N}
  POST /choose   -> {"session_id": "p1", "bases": [...], "extras": [[...12]], "ctx6": [...6]}
                 <- {"action": int, "probs": [...], "value": float, "latency_ms": float, "episode": int}
  POST /feedback -> {"session_id": "p1", "reward": float, "done": true}
                 <- {"episode": int, "reward": float, "baseline": float, "adv": float, "best_reward": float, "updated": bool}
  POST /reset    -> {"session_id": "p1"}
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
import numpy as np

from enterplayer3.arch.gsa_moe import EXP_HIDDEN, GRU_DIM, GSAMoEAgent, load_weights, softmax, symlog
from enterplayer3.arch.gsa_moe_v5 import GSAMoEV5Agent, compute_gae, init_v5_weights
from enterplayer3.games.common import build_action_menu


def load_weights_from(preset_or_path: str = "flagship") -> dict[str, np.ndarray]:
    p = Path(preset_or_path)
    if p.exists() and p.is_file():
        with np.load(p) as data:
            return {k: np.asarray(data[k], dtype=np.float64) for k in data.files}
    return load_weights(preset_or_path)


def _forward_feats(menu: np.ndarray, ctx6: np.ndarray, h: np.ndarray, w: dict[str, np.ndarray]):
    k = menu.shape[0]
    m_in = symlog(menu)
    x0 = np.concatenate([m_in, np.broadcast_to(h, (k, GRU_DIM))], axis=1)
    rms = np.sqrt(np.mean(x0 * x0, axis=1, keepdims=True) + 1e-4)
    xn = x0 / np.maximum(1.0, rms)
    if k > 1:
        q = xn @ w["att_wq"]
        kk = xn @ w["att_wk"]
        v = xn @ w["att_wv"]
        sc = (q @ kk.T) / (q.shape[1] ** 0.5)
        sc -= sc.max(axis=1, keepdims=True)
        att = np.exp(np.clip(sc, -20.0, 0.0))
        att /= att.sum(axis=1, keepdims=True)
        x_att = xn + 0.35 * np.tanh((att @ v) @ w["att_wo"])
    else:
        x_att = xn
    gate_in = np.concatenate([symlog(ctx6), h])
    gates = softmax(gate_in @ w["gate_w"] + w["gate_b"], temp=1.0)
    active_e = tuple(int(i) for i in np.argsort(-gates)[:2])
    g_norm = float(sum(gates[e] for e in active_e))
    a2_mix = np.zeros((k, EXP_HIDDEN), dtype=np.float64)
    for e in active_e:
        a1 = np.tanh(x_att @ w[f"ew1_{e}"] + w[f"eb1_{e}"])
        a2 = np.tanh(a1 @ w[f"ew2_{e}"] + w[f"eb2_{e}"]) + 0.5 * a1
        a2_mix += (gates[e] / max(1e-6, g_norm)) * a2
    pol_res = a2_mix @ w["w_pol"] + m_in @ w["w_lin"]
    return pol_res, a2_mix, m_in


class _Session:
    def __init__(self, weights: dict[str, np.ndarray], preset: str, live_learn: bool) -> None:
        v5_base = init_v5_weights(preset) if "ent_wq" not in weights else weights
        for k, v in weights.items():
            v5_base[k] = v.copy()
        self.anchor = {k: v.copy() for k, v in v5_base.items()}
        self.w = {k: v.copy() for k, v in v5_base.items()}
        self.live_learn = live_learn
        self.agent = GSAMoEV5Agent(self.w, gumbel_noise=0.22 if live_learn else 0.0)
        self.trace: list[dict] = []
        self.episode: int = 0
        self.baseline: float = 0.0
        self.best_reward: float = -1e9


class InferenceHub:
    """Thread-safe multi-session V4b GSA-MoE inference & live-learning hub."""

    def __init__(self, preset_or_path: str = "flagship", live_learn: bool = False, lr: float = 0.03) -> None:
        self.preset = preset_or_path
        self.live_learn = live_learn
        self.lr = lr
        self.base_weights = load_weights_from(preset_or_path)
        self.sessions: dict[str, _Session] = {}
        self._lock = threading.Lock()

    def _get(self, session_id: str) -> _Session:
        if session_id not in self.sessions:
            self.sessions[session_id] = _Session(self.base_weights, self.preset, self.live_learn)
        return self.sessions[session_id]

    def choose(self, payload: dict[str, Any]) -> dict[str, Any]:
        sid = str(payload.get("session_id", "default"))
        bases = [float(x) for x in payload["bases"]]
        extras = [[float(v) for v in row] for row in payload["extras"]]
        ctx6 = [float(x) for x in payload["ctx6"]]
        entities = payload.get("entities")
        step_r = float(payload.get("step_reward", 0.0))
        t0 = time.perf_counter()
        with self._lock:
            sess = self._get(sid)
            h_before = sess.agent.h.copy()
            out = sess.agent.choose(bases, extras, ctx6, entities=entities, reply_fn=None)
            chosen, probs, val = out["action"], out["probs"], out["value"]
            if sess.live_learn:
                sess.trace.append({
                    "bases": bases, "extras": extras, "ctx6": ctx6, "h": h_before,
                    "action": int(chosen), "value": float(val), "step_r": step_r,
                })
                if len(sess.trace) > 256:
                    sess.trace = sess.trace[-256:]
            ep = sess.episode
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "session_id": sid,
            "action": int(chosen),
            "hold_ticks": int(out["hold_ticks"]),
            "probs": [round(float(x), 5) for x in probs],
            "value": round(float(val), 5),
            "latency_ms": round(ms, 3),
            "episode": ep,
            "live_learn": self.live_learn,
        }

    def feedback(self, payload: dict[str, Any]) -> dict[str, Any]:
        sid = str(payload.get("session_id", "default"))
        reward = float(payload.get("reward", 0.0))
        done = bool(payload.get("done", True))
        with self._lock:
            sess = self._get(sid)
            sess.episode += 1
            if reward > sess.best_reward:
                sess.best_reward = reward
            adv = reward - sess.baseline if sess.episode > 1 else reward
            sess.baseline = 0.85 * sess.baseline + 0.15 * reward
            updated = False

            if sess.live_learn and sess.trace:
                from enterplayer3.trainer import distill_v4b
                recent = sess.trace[-96:]
                # Per-step GAE using V5's own DreamerV3 symlog distributional value head V(s_t)
                step_rs = [float(r.get("step_r", 0.0)) for r in recent]
                step_rs[-1] += reward
                vals = [float(r.get("value", 0.0)) for r in recent]
                dones = [False] * (len(recent) - 1) + [done]
                gae_adv, _ = compute_gae(step_rs, vals, dones)
                steps = []
                for idx_r, rec in enumerate(recent):
                    bases = np.asarray(rec["bases"], dtype=np.float64)
                    menu = build_action_menu(rec["bases"], rec["extras"], rec["ctx6"])
                    probs = softmax(bases, temp=1.0)
                    pi = probs.copy()
                    a = int(rec["action"])
                    if gae_adv[idx_r] >= 0.0:
                        pi = 0.55 * probs + 0.45 * np.eye(len(bases))[a]
                    else:
                        pi[a] *= 0.25
                        pi /= max(1e-8, float(pi.sum()))
                    steps.append({"menu": menu, "ctx6": rec["ctx6"], "pi": pi})
                z_val = float(np.clip(reward, -1.0, 1.0))
                new_w, _ = distill_v4b(
                    [{"steps": steps, "z": z_val}],
                    init_w=sess.w,
                    epochs=2,
                    lr=self.lr,
                    anchor_reg=0.02,
                    seed=sess.episode + 17,
                )
                for k_w, v_w in new_w.items():
                    sess.w[k_w][...] = v_w
                sess.agent.gumbel_noise = max(0.04, 0.20 * (0.95 ** sess.episode))
                updated = True

            if done:
                sess.trace.clear()
                sess.agent.reset()

            return {
                "session_id": sid,
                "episode": sess.episode,
                "reward": round(reward, 3),
                "baseline": round(sess.baseline, 3),
                "adv": round(adv, 3),
                "best_reward": round(sess.best_reward, 3),
                "updated": updated,
            }

    def reset(self, session_id: str = "default") -> dict[str, Any]:
        with self._lock:
            if session_id in self.sessions:
                self.sessions[session_id].trace.clear()
                self.sessions[session_id].agent.reset()
        return {"session_id": session_id, "reset": True}


def make_server(
    host: str = "127.0.0.1",
    port: int = 7337,
    preset_or_path: str = "flagship",
    live_learn: bool = False,
    lr: float = 0.03,
) -> ThreadingHTTPServer:
    hub = InferenceHub(preset_or_path, live_learn=live_learn, lr=lr)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._send(200, {"ok": True})

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send(200, {"status": "ok", "preset": hub.preset, "live_learn": hub.live_learn, "sessions": len(hub.sessions)})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(body.decode("utf-8"))
                if self.path == "/choose":
                    self._send(200, hub.choose(payload))
                elif self.path == "/feedback":
                    self._send(200, hub.feedback(payload))
                elif self.path == "/reset":
                    self._send(200, hub.reset(str(payload.get("session_id", "default"))))
                else:
                    self._send(404, {"error": "not found"})
            except Exception as exc:
                self._send(400, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), Handler)


def serve_forever(
    host: str = "127.0.0.1",
    port: int = 7337,
    preset_or_path: str = "flagship",
    live_learn: bool = False,
    lr: float = 0.03,
) -> None:
    srv = make_server(host, port, preset_or_path, live_learn=live_learn, lr=lr)
    print(json.dumps({"listening": f"http://{host}:{port}", "preset": preset_or_path, "live_learn": live_learn}), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
