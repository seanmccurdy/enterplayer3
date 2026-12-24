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


def test_http_inference_hub_and_es_trainer():
    from enterplayer3.server import InferenceHub
    from enterplayer3.trainer import train_es

    hub = InferenceHub("flagship", live_learn=True)
    body = hub.choose({
        "session_id": "hero_0",
        "bases": [0.1, 0.4, -0.2],
        "extras": [[0.0] * 12 for _ in range(3)],
        "ctx6": [0.1, 0.2, 0.0, 0.5, 0.0, 0.0],
    })
    assert 0 <= body["action"] < 3
    assert body["latency_ms"] >= 0.0
    assert body["live_learn"] is True
    fb = hub.feedback({"session_id": "hero_0", "reward": 1.0, "done": True})
    assert fb["episode"] == 1 and fb["updated"] is True
    assert hub.reset("hero_0")["reset"] is True

    # Tiny 2-generation ES smoke test
    w, stats = train_es(lambda _w, _s: float(np.tanh(_w["w_lin"][0])), generations=2, pop_pairs=2, seed=7)
    assert "w_pol" in w and stats["episodes"] == 8


def test_full_v4b_end_to_end_training(tmp_path):
    from enterplayer3.trainer import train_v4b_game

    out_npz = tmp_path / "battlesnake_v4b.npz"
    w, stats = train_v4b_game("battlesnake", games=2, epochs=2, budget_ms=6.0, out_path=out_npz, seed=99)
    assert out_npz.exists()
    assert stats["method"] == "v4b_end_to_end_bptt"
    assert stats["episodes"] == 2 and stats["steps"] > 0
    assert "att_wq" in w and "gru_wz" in w and "w_vdist" in w


def test_v5_entity_attention_duration_and_gae():
    from enterplayer3.arch.gsa_moe_v5 import GSAMoEV5Agent, HOLD_BUCKETS, compute_gae

    agent = GSAMoEV5Agent()
    entities = [
        [1.0, 0.25, 0.0, -0.2, 0.0, 1.0, 0.0, 0.8],  # enemy ahead
        [2.0, 0.40, 0.1, 0.0, 0.0, 0.0, 1.0, 0.9],   # pit ahead
    ]
    out = agent.choose([0.2, 0.6, -0.3], [[0.0] * 12 for _ in range(3)], [0.1] * 6, entities=entities)
    assert 0 <= out["action"] < 3
    assert out["hold_ticks"] in HOLD_BUCKETS
    adv, ret = compute_gae([0.05, 0.05, -1.0], [0.2, 0.1, -0.1], [False, False, True])
    assert adv.shape == (3,) and adv[2] < 0.0 and ret.shape == (3,)


def test_hillclimb_standard_workflow(tmp_path):
    from enterplayer3.hillclimb import hillclimb_game

    rep = hillclimb_game("battlesnake", rounds=1, train_games=2, eval_pairs=1, epochs=2, budget_ms=6.0, out_dir=tmp_path)
    assert (tmp_path / "champion.npz").exists()
    assert (tmp_path / "hillclimb_report.json").exists()
    assert len(rep["rounds"]) == 2  # Gen 0 + Gen 1
