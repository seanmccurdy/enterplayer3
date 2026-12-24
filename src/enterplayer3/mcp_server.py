"""Zero-dependency JSON-RPC 2.0 stdio MCP server for EnterPlayer3 (REA-style agent integration)."""
from __future__ import annotations

import json
import sys

from enterplayer3 import __version__
from enterplayer3.agents import AGENT_CATALOG
from enterplayer3.arena import run_paired_match
from enterplayer3.audit import run_benchmark_audit
from enterplayer3.browser_bridge import play_browser_game
from enterplayer3.games import GAMES
from enterplayer3.hillclimb import hillclimb_game

TOOLS = [
    {
        "name": "list_games",
        "description": "List all bundled multi-genre games available in EnterPlayer3.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "list_agents",
        "description": "List curated V4b GSA-MoE agents and built-in baselines.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "run_match",
        "description": "Run a side-swapped paired match between two agents in any bundled game and return W-D-L, Elo delta, and p95 latency.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "game": {"type": "string", "enum": sorted(GAMES)},
                "agent_a": {"type": "string"},
                "agent_b": {"type": "string"},
                "pairs": {"type": "integer", "default": 4},
                "seed": {"type": "integer", "default": 1000},
                "budget_ms": {"type": "number", "default": 16.0},
            },
            "required": ["game", "agent_a", "agent_b"],
        },
    },
    {
        "name": "run_benchmark_audit",
        "description": "Run the objective Benchmark Credibility Audit (raw Hanabi 2P score /25 and win rate vs C++17 Depth-6 Othello Boss).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "agents": {"type": "array", "items": {"type": "string"}, "default": ["baseline", "gsa-moe", "gsa-moe-soup"]},
                "hanabi_games": {"type": "integer", "default": 10},
                "othello_pairs": {"type": "integer", "default": 6},
            },
        },
    },
    {
        "name": "play_browser_game",
        "description": "Drop EnterPlayer3 V4b GSA-MoE into a live HTML5/Three.js browser game URL via Playwright (uses window.__enterplayer3__ SDK hook if present, otherwise black-box canvas vision + WASD/mouse/ability controls).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "seconds": {"type": "number", "default": 15.0},
                "hz": {"type": "number", "default": 8.0},
                "preset": {"type": "string", "enum": ["flagship", "soup"], "default": "flagship"},
                "headless": {"type": "boolean", "default": True},
            },
            "required": ["url"],
        },
    },
    {
        "name": "hillclimb_game",
        "description": "Run the official EnterPlayer3 4-stage new-game workflow: Gen0 baseline -> offline search rollouts + hard-case oversampling -> end-to-end distill_v4b -> strict held-out checkpoint gating -> champion.npz.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "game": {"type": "string", "enum": sorted(GAMES)},
                "rounds": {"type": "integer", "default": 2},
                "train_games": {"type": "integer", "default": 8},
                "eval_pairs": {"type": "integer", "default": 4},
                "epochs": {"type": "integer", "default": 6},
            },
            "required": ["game"],
        },
    },
]


def handle_request(req: dict) -> dict | None:
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "enterplayer3", "version": __version__},
            },
        }
    if method == "notifications/initialized":
        return None
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        try:
            if name == "list_games":
                payload = {"games": sorted(GAMES)}
            elif name == "list_agents":
                payload = AGENT_CATALOG
            elif name == "run_match":
                payload = run_paired_match(
                    args["game"], args["agent_a"], args["agent_b"],
                    pairs=int(args.get("pairs", 4)),
                    seed=int(args.get("seed", 1000)),
                    budget_ms=float(args.get("budget_ms", 16.0)),
                )
            elif name == "run_benchmark_audit":
                payload = run_benchmark_audit(
                    args.get("agents"),
                    n_hanabi=int(args.get("hanabi_games", 10)),
                    n_othello_pairs=int(args.get("othello_pairs", 6)),
                )
            elif name == "play_browser_game":
                payload = play_browser_game(
                    args["url"],
                    seconds=float(args.get("seconds", 15.0)),
                    hz=float(args.get("hz", 8.0)),
                    preset=str(args.get("preset", "flagship")),
                    headless=bool(args.get("headless", True)),
                )
            elif name == "hillclimb_game":
                payload = hillclimb_game(
                    args["game"],
                    rounds=int(args.get("rounds", 2)),
                    train_games=int(args.get("train_games", 8)),
                    eval_pairs=int(args.get("eval_pairs", 4)),
                    epochs=int(args.get("epochs", 6)),
                )
            else:
                raise ValueError(f"Unknown tool: {name}")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"isError": True, "content": [{"type": "text", "text": str(exc)}]},
            }
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def run_stdio_mcp() -> None:
    """Line-delimited JSON-RPC 2.0 loop over stdin/stdout."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    run_stdio_mcp()
