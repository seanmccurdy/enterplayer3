# Real-Time Browser Games (`p3 play-url`)

EnterPlayer3 `v0.2.0` adds a **model-free reactive mode (`reply_fn=None`, `<1 ms` policy inference)** and a **Playwright browser bridge** so the same `V4b GSA-MoE` core can play live HTML5/WebGL/Three.js browser games.

## Quickstart

```bash
pip install "enterplayer3[browser]"
playwright install chromium

# Drop EnterPlayer3 into any live browser game (e.g., Moonslam 3v3 Three.js arena)
p3 play-url https://hazy-urchin-75d5.here.now/ --seconds 15 --hz 8 --headed
```

## Two Observation Modes (Auto-Detected)

### 1. Black-Box Canvas Vision (Works on Any URL)
When a game exposes no DOM state during play (e.g., Three.js WebGL `<canvas>` games), EnterPlayer3 automatically:
1. Downsamples the active `<canvas>` (or viewport PNG fallback) to `16×16` RGB in pure NumPy.
2. Computes frame-to-frame motion energy and salient target centroids (`dx, dy, dist`).
3. Runs `GSAMoEAgent.choose(..., reply_fn=None)` over 12 universal real-time macro-actions (`WASD` 8-way movement + mouse aim + `LMB` / `Q` / `Space` / `E`).

### 2. Optional 10-Line Game-Dev SDK Hook (`window.__enterplayer3__`)
If you are building your own browser/Three.js game and want EnterPlayer3 to play with exact structured state (zero vision noise, `<5 ms` per tick), expose `window.__enterplayer3__`:

```js
window.__enterplayer3__ = {
  observe() {
    return {
      bases: [0.5, 0.2, -0.1],                 // K 1-ply action scores
      extras: [[...12 floats], ...],           // K × 12 normalized action features
      ctx6: [t, hpDiff, scoreDiff, x, y, cd],  // 6 global state scalars
    };
  },
  act(actionIndex) {
    // Execute the chosen action in your game loop
  },
};
```

`p3 play-url` detects `window.__enterplayer3__` automatically and switches from vision mode to exact SDK mode.
