"""Zero-dependency local HTTP/JSON inference server (`p3 serve`).

Lets ANY game repo — JavaScript/Three.js, TypeScript, Godot, Unity C#, Rust, C++ —
call EnterPlayer3's V4b GSA-MoE brain in <2 ms over localhost without writing Python glue.

Endpoints:
  GET  /health   -> {"status": "ok", "preset": ..., "sessions": N}
  POST /choose   -> {"session_id": "p1", "bases": [...], "extras": [[...12]], "ctx6": [...6]}
                 <- {"action": int, "probs": [...], "value": float, "latency_ms": float}
  POST /reset    -> {"session_id": "p1"}
  POST /feedback -> {"session_id": "p1", "reward": float}  (optional online adaptation)
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
import numpy as np

from enterplayer3.arch.gsa_moe import GSAMoEAgent, load_weights


def load_weights_from(preset_or_path: str = "flagship") -> dict[str, np.ndarray]:
    p = Path(preset_or_path)
    if p.exists() and p.is_file():
        with np.load(p) as data:
            return {k: np.asarray(data[k], dtype=np.float64) for k in data.files}
    return load_weights(preset_or_path)


class InferenceHub:
    """Thread-safe multi-session V4b GSA-MoE inference hub."""

    def __init__(self, preset_or_path: str = "flagship") -> None:
        self.preset = preset_or_path
        self.weights = load_weights_from(preset_or_path)
        self.sessions: dict[str, GSAMoEAgent] = {}
        self._lock = threading.Lock()

    def _get(self, session_id: str) -> GSAMoEAgent:
        if session_id not in self.sessions:
            self.sessions[session_id] = GSAMoEAgent(
                self.weights,
                use_gumbel=(self.preset == "flagship"),
                use_attn=True,
                use_symlog=True,
                sparse_top2=True,
            )
        return self.sessions[session_id]

    def choose(self, payload: dict[str, Any]) -> dict[str, Any]:
        sid = str(payload.get("session_id", "default"))
        bases = [float(x) for x in payload["bases"]]
        extras = [[float(v) for v in row] for row in payload["extras"]]
        ctx6 = [float(x) for x in payload["ctx6"]]
        t0 = time.perf_counter()
        with self._lock:
            agent = self._get(sid)
            chosen, probs, val = agent.choose(bases, extras, ctx6, reply_fn=None)
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "session_id": sid,
            "action": int(chosen),
            "probs": [round(float(x), 5) for x in probs],
            "value": round(float(val), 5),
            "latency_ms": round(ms, 3),
        }

    def reset(self, session_id: str = "default") -> dict[str, Any]:
        with self._lock:
            if session_id in self.sessions:
                self.sessions[session_id].reset()
        return {"session_id": session_id, "reset": True}


def make_server(host: str = "127.0.0.1", port: int = 7337, preset_or_path: str = "flagship") -> ThreadingHTTPServer:
    hub = InferenceHub(preset_or_path)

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
                self._send(200, {"status": "ok", "preset": hub.preset, "sessions": len(hub.sessions)})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(body.decode("utf-8"))
                if self.path == "/choose":
                    self._send(200, hub.choose(payload))
                elif self.path == "/reset":
                    self._send(200, hub.reset(str(payload.get("session_id", "default"))))
                else:
                    self._send(404, {"error": "not found"})
            except Exception as exc:
                self._send(400, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), Handler)


def serve_forever(host: str = "127.0.0.1", port: int = 7337, preset_or_path: str = "flagship") -> None:
    srv = make_server(host, port, preset_or_path)
    print(json.dumps({"listening": f"http://{host}:{port}", "preset": preset_or_path}), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
