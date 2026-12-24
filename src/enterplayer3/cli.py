"""EnterPlayer3 CLI — Play Anything (modeled on morluto/rea's clean CLI + MCP workflow)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from enterplayer3.agents import AGENT_CATALOG
from enterplayer3.arena import run_paired_match
from enterplayer3.audit import run_benchmark_audit
from enterplayer3.browser_bridge import play_browser_game
from enterplayer3.games import GAMES
from enterplayer3.hillclimb import hillclimb_game
from enterplayer3.mcp_server import run_stdio_mcp
from enterplayer3.server import serve_forever
from enterplayer3.trainer import train_v4b_game

ADAPTER_TEMPLATE = '''"""Game adapter template for `{game_name}` -> Playlab V4b GSA-MoE."""
from __future__ import annotations

import math
from enterplayer3.arch.gsa_moe import GSAMoEAgent, load_weights


def make_{game_name}_agent(preset: str = "flagship", budget_ms: float = 16.0):
    core = GSAMoEAgent(load_weights(preset), use_gumbel=(preset == "flagship"))

    def act(obs: dict) -> int:
        legal_moves = obs["moves"]
        if len(legal_moves) <= 1:
            return 0
        # 1. Provide fast 1-ply base scores & 12-dim game features per legal action
        bases = [0.0 for _ in legal_moves]
        extras = [[0.0] * 12 for _ in legal_moves]
        # 2. Provide 6-dim global state context (fed into the BPTT GRU + MoE router)
        ctx6 = [0.0] * 6

        # 3. Provide a 1-step or shallow simulator reply_fn(action_idx, sim_i) -> float in [-1, 1]
        def reply_fn(idx: int, sim_i: int) -> float:
            return math.tanh(bases[idx])

        chosen, _pi, _val = core.choose(bases, extras, ctx6, reply_fn, budget_ms=budget_ms)
        return chosen

    return act
'''


def scaffold_game_adapter(game_name: str, out_dir: str = ".") -> str:
    clean = "".join(c if c.isalnum() or c == "_" else "_" for c in game_name.lower()).strip("_") or "custom_game"
    target = Path(out_dir) / f"adapter_{clean}.py"
    target.write_text(ADAPTER_TEMPLATE.format(game_name=clean))
    return str(target.resolve())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="enterplayer3", description="EnterPlayer3 — Unified Game-Agnostic Agent Lab (V4b GSA-MoE + CLI + MCP)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("games", help="List all bundled games")
    sub.add_parser("agents", help="List curated agents and baselines")

    p_match = sub.add_parser("match", help="Run a side-swapped paired match between two agents")
    p_match.add_argument("game", choices=sorted(GAMES))
    p_match.add_argument("agent_a")
    p_match.add_argument("agent_b")
    p_match.add_argument("--pairs", type=int, default=6)
    p_match.add_argument("--seed", type=int, default=1000)
    p_match.add_argument("--budget-ms", type=float, default=16.0)

    p_audit = sub.add_parser("audit", help="Run the Benchmark Credibility Audit (Hanabi /25 + C++17 D6 Othello Boss)")
    p_audit.add_argument("--agents", nargs="+", default=["baseline", "gsa-moe", "gsa-moe-soup"])
    p_audit.add_argument("--hanabi-games", type=int, default=10)
    p_audit.add_argument("--othello-pairs", type=int, default=6)

    p_onboard = sub.add_parser("onboard", help="Scaffold a new game adapter for V4b GSA-MoE")
    p_onboard.add_argument("game_name")
    p_onboard.add_argument("--out-dir", default=".")

    p_play = sub.add_parser("play-url", help="Drop EnterPlayer3 into a live real-time browser game via Playwright")
    p_play.add_argument("url")
    p_play.add_argument("--seconds", type=float, default=15.0)
    p_play.add_argument("--hz", type=float, default=8.0)
    p_play.add_argument("--preset", choices=["flagship", "soup"], default="flagship")
    p_play.add_argument("--headed", action="store_true", help="Show the live Chromium window while playing")
    p_play.add_argument("--no-auto-play", action="store_true", help="Do not auto-click Play/Start buttons")
    p_play.add_argument("--screenshot", default=None, help="Optional path to save an end-of-run screenshot")

    p_serve = sub.add_parser("serve", help="Run local HTTP/JSON inference & live-learning server for JS/Three.js, Godot, Unity, or Rust games")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=7337)
    p_serve.add_argument("--weights", default="flagship", help="Preset ('flagship'|'soup') or path to custom .npz checkpoint")
    p_serve.add_argument("--live-learn", action="store_true", help="Enable real-time online policy updates via POST /feedback")
    p_serve.add_argument("--lr", type=float, default=0.03, help="Online learning rate when --live-learn is enabled")

    p_train = sub.add_parser("train", help="Run full end-to-end V4b GSA-MoE training (Gumbel traces + BPTT GRU + Attn + MoE + Symlog Two-Hot)")
    p_train.add_argument("game", choices=sorted(GAMES))
    p_train.add_argument("--games", type=int, default=8, help="Number of search-improved rollout games to collect")
    p_train.add_argument("--epochs", type=int, default=10, help="Number of end-to-end BPTT distillation epochs")
    p_train.add_argument("--preset", choices=["flagship", "soup"], default="flagship")
    p_train.add_argument("--out", default="v4b_trained.npz", help="Output .npz checkpoint path")

    p_hc = sub.add_parser("hillclimb", help="Standard new-game workflow: Gen0 baseline -> offline rollouts + hard-case replay -> distill_v4b -> gated champion.npz")
    p_hc.add_argument("game", choices=sorted(GAMES))
    p_hc.add_argument("--rounds", type=int, default=2)
    p_hc.add_argument("--train-games", type=int, default=8)
    p_hc.add_argument("--eval-pairs", type=int, default=4)
    p_hc.add_argument("--epochs", type=int, default=8)
    p_hc.add_argument("--out-dir", default=None)

    sub.add_parser("setup", help="Print ready-to-paste MCP & Agent Skill setup for Claude Code, Cursor, Antigravity, and Codex")
    sub.add_parser("mcp", help="Start the stdio MCP server for AI coding agents")

    args = parser.parse_args(argv)
    if args.cmd == "games":
        print(json.dumps({"games": sorted(GAMES)}, indent=2))
        return 0
    if args.cmd == "agents":
        print(json.dumps(AGENT_CATALOG, indent=2))
        return 0
    if args.cmd == "match":
        res = run_paired_match(args.game, args.agent_a, args.agent_b, pairs=args.pairs, seed=args.seed, budget_ms=args.budget_ms)
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "audit":
        res = run_benchmark_audit(args.agents, n_hanabi=args.hanabi_games, n_othello_pairs=args.othello_pairs)
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "onboard":
        path = scaffold_game_adapter(args.game_name, args.out_dir)
        print(json.dumps({"scaffolded": path}, indent=2))
        return 0
    if args.cmd == "play-url":
        res = play_browser_game(
            args.url,
            seconds=args.seconds,
            hz=args.hz,
            preset=args.preset,
            headless=not args.headed,
            auto_click_play=not args.no_auto_play,
            screenshot_out=args.screenshot,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "serve":
        serve_forever(host=args.host, port=args.port, preset_or_path=args.weights, live_learn=args.live_learn, lr=args.lr)
        return 0
    if args.cmd == "train":
        _, stats = train_v4b_game(args.game, games=args.games, epochs=args.epochs, preset=args.preset, out_path=args.out)
        print(json.dumps(stats, indent=2))
        return 0
    if args.cmd == "hillclimb":
        rep = hillclimb_game(
            args.game,
            rounds=args.rounds,
            train_games=args.train_games,
            eval_pairs=args.eval_pairs,
            epochs=args.epochs,
            out_dir=args.out_dir,
        )
        print(json.dumps(rep, indent=2))
        return 0
    if args.cmd == "setup":
        cfg = {
            "mcpServers": {
                "enterplayer3": {
                    "command": "enterplayer3-mcp",
                }
            },
            "skill_path": "skills/enterplayer3/SKILL.md",
            "quick_test": "p3 match othello gsa-moe baseline --pairs 4",
        }
        print(json.dumps(cfg, indent=2))
        return 0
    if args.cmd == "mcp":
        run_stdio_mcp()
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
