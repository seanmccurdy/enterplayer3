"""Playwright browser bridge: drop EnterPlayer3 V4b GSA-MoE into live real-time HTML5/Three.js web games."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any
import numpy as np

from enterplayer3.arch.gsa_moe import GSAMoEAgent, load_weights
from enterplayer3.vision import MACRO_ACTIONS, FrameEncoder, decode_png_rgb_16x16

_PRESERVE_WEBGL_JS = """() => {
  const orig = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function(type, attrs) {
    if (type === 'webgl' || type === 'webgl2' || type === 'experimental-webgl') {
      attrs = Object.assign({}, attrs || {}, { preserveDrawingBuffer: true });
    }
    return orig.call(this, type, attrs);
  };
}"""

_CANVAS_SAMPLE_JS = """() => {
  const canvases = Array.from(document.querySelectorAll('canvas'))
    .filter(c => c.width > 0 && c.height > 0)
    .sort((a, b) => (b.width * b.height) - (a.width * a.height));
  const tmp = document.createElement('canvas');
  tmp.width = 16; tmp.height = 16;
  const ctx = tmp.getContext('2d', { willReadFrequently: true });
  for (const src of canvases) {
    try {
      ctx.clearRect(0, 0, 16, 16);
      ctx.drawImage(src, 0, 0, 16, 16);
      const data = ctx.getImageData(0, 0, 16, 16).data;
      let sum = 0;
      const rgb = new Array(16 * 16 * 3);
      for (let i = 0, j = 0; i < data.length; i += 4, j += 3) {
        rgb[j] = data[i]; rgb[j+1] = data[i+1]; rgb[j+2] = data[i+2];
        sum += data[i] + data[i+1] + data[i+2];
      }
      if (sum > 256) return rgb;
    } catch (e) {}
  }
  return null;
}"""

_SDK_PROBE_JS = """() => {
  const hook = window.__enterplayer3__;
  if (!hook || typeof hook.observe !== 'function' || typeof hook.act !== 'function') return null;
  return hook.observe();
}"""


def _require_playwright():
    try:
        from playwright.sync_api import sync_playwright
        return sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Browser mode requires Playwright. Install with:\n"
            "  pip install 'enterplayer3[browser]' && playwright install chromium"
        ) from exc


def play_browser_game(
    url: str,
    seconds: float = 15.0,
    hz: float = 8.0,
    preset: str = "flagship",
    headless: bool = True,
    auto_click_play: bool = True,
    screenshot_out: str | None = None,
) -> dict[str, Any]:
    """Launch Chromium, open `url`, and drive the game live with EnterPlayer3 V4b GSA-MoE."""
    sync_playwright = _require_playwright()
    agent = GSAMoEAgent(
        load_weights(preset),
        use_gumbel=(preset == "flagship"),
        use_attn=True,
        use_symlog=True,
        sparse_top2=True,
        gumbel_noise=0.15,
    )
    encoder = FrameEncoder()
    period = 1.0 / max(1.0, hz)
    policy_ms: list[float] = []
    action_counts: dict[str, int] = {}
    motions: list[float] = []
    held_keys: set[str] = set()
    obs_mode = "canvas_vision"
    clicked_start = False

    vw, vh = (1280, 720) if not headless else (640, 360)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        context = browser.new_context(viewport={"width": vw, "height": vh})
        context.add_init_script(_PRESERVE_WEBGL_JS)
        page = context.new_page()
        cdp = context.new_cdp_session(page)
        page.goto(url, wait_until="domcontentloaded", timeout=30000)
        page.wait_for_timeout(2500)

        if auto_click_play:
            for label in ("Play", "PLAY", "Start", "START", "Join", "Enter"):
                loc = page.get_by_role("button", name=label)
                try:
                    if loc.count() > 0 and loc.first.is_visible():
                        loc.first.click(timeout=2000)
                        clicked_start = True
                        page.wait_for_timeout(1200)
                        break
                except Exception:
                    continue

        t_start = time.perf_counter()
        t_end = t_start + max(1.0, seconds)
        ticks = 0

        while time.perf_counter() < t_end:
            tick_t0 = time.perf_counter()

            # Path 1: Native 10-line game-dev hook (window.__enterplayer3__)
            sdk_obs = None
            try:
                sdk_obs = page.evaluate(_SDK_PROBE_JS)
            except Exception:
                sdk_obs = None

            if isinstance(sdk_obs, dict) and "bases" in sdk_obs and "extras" in sdk_obs and "ctx6" in sdk_obs:
                obs_mode = "sdk_hook"
                p0 = time.perf_counter()
                chosen, _, _ = agent.choose(sdk_obs["bases"], sdk_obs["extras"], sdk_obs["ctx6"], reply_fn=None)
                policy_ms.append((time.perf_counter() - p0) * 1000.0)
                page.evaluate("(idx) => window.__enterplayer3__.act(idx)", int(chosen))
                act_name = f"sdk_action_{chosen}"
                action_counts[act_name] = action_counts.get(act_name, 0) + 1
            else:
                # Path 2: Black-box canvas vision (fast 16x16 canvas read, PNG fallback)
                rgb_flat = None
                try:
                    rgb_flat = page.evaluate(_CANVAS_SAMPLE_JS)
                except Exception:
                    rgb_flat = None
                if rgb_flat is not None:
                    frame = np.asarray(rgb_flat, dtype=np.float32).reshape(16, 16, 3) / 255.0
                else:
                    obs_mode = "cdp_vision"
                    try:
                        b64 = cdp.send("Page.captureScreenshot", {"format": "jpeg", "quality": 35}).get("data")
                    except Exception:
                        b64 = None
                    rgb_flat = page.evaluate("""(b64) => new Promise((res) => {
                      if (!b64) return res(null);
                      const img = new Image();
                      img.onload = () => {
                        const c = document.createElement('canvas'); c.width = 16; c.height = 16;
                        const ctx = c.getContext('2d'); ctx.drawImage(img, 0, 0, 16, 16);
                        const d = ctx.getImageData(0, 0, 16, 16).data;
                        const out = new Array(16*16*3);
                        for (let i=0, j=0; i<d.length; i+=4, j+=3) { out[j]=d[i]; out[j+1]=d[i+1]; out[j+2]=d[i+2]; }
                        res(out);
                      };
                      img.onerror = () => res(null);
                      img.src = 'data:image/jpeg;base64,' + b64;
                    })""", b64) if b64 else None
                    frame = (np.asarray(rgb_flat, dtype=np.float32).reshape(16, 16, 3) / 255.0) if rgb_flat else np.zeros((16, 16, 3), dtype=np.float32)

                p0 = time.perf_counter()
                bases, extras, ctx6, (tx, ty), mean_motion = encoder.encode(frame)
                chosen, _, _ = agent.choose(bases, extras, ctx6, reply_fn=None)
                policy_ms.append((time.perf_counter() - p0) * 1000.0)
                encoder.mark_used(chosen)
                motions.append(mean_motion)

                act = MACRO_ACTIONS[chosen]
                act_name = act["name"]
                action_counts[act_name] = action_counts.get(act_name, 0) + 1

                # Aim mouse smoothly toward salient target
                aim_x = int(np.clip(vw * 0.5 + tx * (vw * 0.35), 40, vw - 40))
                aim_y = int(np.clip(vh * 0.5 + ty * (vh * 0.35), 40, vh - 40))
                page.mouse.move(aim_x, aim_y)

                # Release old keys & hold new movement/ability keys
                desired = set(act.get("keys", []))
                for k in list(held_keys - desired):
                    page.keyboard.up(k)
                    held_keys.discard(k)
                for k in desired - held_keys:
                    page.keyboard.down(k)
                    held_keys.add(k)
                if act.get("click") == "left":
                    page.mouse.down()
                    page.wait_for_timeout(60)
                    page.mouse.up()

            ticks += 1
            rem = period - (time.perf_counter() - tick_t0)
            if rem > 0:
                time.sleep(rem)

        for k in list(held_keys):
            page.keyboard.up(k)
        if screenshot_out:
            try:
                Path(screenshot_out).parent.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=screenshot_out, timeout=5000)
            except Exception:
                screenshot_out = None
        elapsed = max(0.001, time.perf_counter() - t_start)
        browser.close()

    return {
        "url": url,
        "preset": preset,
        "obs_mode": obs_mode,
        "clicked_start": clicked_start,
        "ticks": ticks,
        "elapsed_s": round(elapsed, 2),
        "effective_hz": round(ticks / elapsed, 2),
        "p95_policy_ms": round(float(np.percentile(policy_ms, 95)), 2) if policy_ms else None,
        "mean_motion": round(float(np.mean(motions)), 4) if motions else None,
        "action_counts": action_counts,
        "screenshot": screenshot_out,
    }
