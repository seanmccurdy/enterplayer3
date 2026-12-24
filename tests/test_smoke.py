"""Smoke tests for EnterPlayer3 (V4b GSA-MoE, 6 bundled games, CLI, MCP, and Audit)."""
from __future__ import annotations

import json
import numpy as np
from enterplayer3.arch.gsa_moe import GSAMoEAgent, load_weights
from enterplayer3.arena import run_paired_match
from enterplayer3.audit import run_benchmark_audit
from enterplayer3.cli import scaffold_game_adapter
from enterplayer3.games import GAMES
from enterplayer3.mcp_server import handle_request
from enterplayer3.vision import MACRO_ACTIONS, FrameEncoder


def test_all_bundled_games_with_flagship():
    for game in sorted(GAMES):
        res = run_paired_match(game, "gsa-moe", "random", pairs=1, seed=42, budget_ms=8.0)
        assert res["games"] == 2
        assert 0.0 <= res["score_pct"] <= 100.0


def test_soup_preset_runs():
    res = run_paired_match("othello", "gsa-moe-soup", "baseline", pairs=1, seed=77, budget_ms=10.0)
    assert res["games"] == 2


def test_benchmark_audit_runs():
    out = run_benchmark_audit(["gsa-moe"], n_hanabi=2, n_othello_pairs=1)
    assert "gsa-moe" in out
    assert out["gsa-moe"]["hanabi_raw_mean_25"] >= 0.0
    assert 0.0 <= out["gsa-moe"]["othello_vs_boss_pct"] <= 100.0


def test_mcp_protocol_tools():
    init = handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init["result"]["serverInfo"]["name"] == "enterplayer3"
    tools = handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {t["name"] for t in tools["result"]["tools"]}
    assert {"list_games", "list_agents", "run_match", "run_benchmark_audit", "play_browser_game"} <= names
    call = handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_games", "arguments": {}}})
    payload = json.loads(call["result"]["content"][0]["text"])
    assert len(payload["games"]) == 6


def test_reactive_vision_mode():
    agent = GSAMoEAgent(load_weights("flagship"))
    enc = FrameEncoder()
    f0 = np.zeros((16, 16, 3), dtype=np.float32)
    f1 = np.zeros((16, 16, 3), dtype=np.float32)
    f1[2:5, 11:14, 0] = 1.0  # bright moving target in upper-right
    enc.encode(f0)
    bases, extras, ctx6, (tx, ty), motion = enc.encode(f1)
    assert len(bases) == len(MACRO_ACTIONS) == 12
    assert motion > 0.0 and tx > 0.0 and ty < 0.0
    chosen, probs, val = agent.choose(bases, extras, ctx6, reply_fn=None)
    assert 0 <= chosen < 12
    assert abs(float(probs.sum()) - 1.0) < 1e-5
    assert -1.0 <= val <= 1.0


def test_scaffold_adapter(tmp_path):
    p = scaffold_game_adapter("Connect-4", str(tmp_path))
    assert p.endswith("adapter_connect_4.py")
