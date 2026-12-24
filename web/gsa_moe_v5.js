/**
 * EnterPlayer3 V5 Pure-JS 60 FPS Runtime (~0.05 ms/frame, ZERO HTTP latency!).
 * Runs the exact V5 GSA-MoE forward pass (Entity Cross-Attention + GRU + Action-Set Attention
 * + Top-2 Sparse MoE + Hold-Duration Head) directly inside any browser / Three.js game!
 */
export const HOLD_BUCKETS = [1, 2, 4, 8, 12];

const symlog = (x) => Math.sign(x) * Math.log1p(Math.abs(x));
const sigmoid = (x) => 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, x))));

function softmax(arr) {
  let mx = -Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i] > mx) mx = arr[i];
  const ex = arr.map((v) => Math.exp(Math.max(-30, v - mx)));
  const sum = ex.reduce((a, b) => a + b, 0) || 1;
  return ex.map((v) => v / sum);
}

function matvec(vec, mat, bias = null) {
  const outDim = mat[0].length;
  const out = new Array(outDim).fill(0);
  for (let i = 0; i < vec.length; i++) {
    const vi = vec[i], row = mat[i];
    for (let j = 0; j < outDim; j++) out[j] += vi * row[j];
  }
  if (bias) for (let j = 0; j < outDim; j++) out[j] += bias[j];
  return out;
}

export class GSAMoEV5JS {
  constructor(weights) {
    this.w = weights;
    this.h = new Array(16).fill(0);
  }

  reset() {
    this.h.fill(0);
  }

  choose(bases, extras, ctx6, entities = null) {
    const k = bases.length;
    if (k <= 1) return { action: 0, hold_ticks: 1, probs: [1.0] };
    const w = this.w;

    // 1. Optional Entity Cross-Attention -> delta_ctx6
    let ctx = ctx6.slice(0, 6);
    if (entities && entities.length > 0 && w.ent_wq) {
      const qIn = ctx.map(symlog).concat(this.h);
      const q = matvec(qIn, w.ent_wq);
      const scale = 1 / Math.sqrt(q.length);
      const Ks = entities.map((e) => matvec(e.slice(0, 8).map(symlog), w.ent_wk));
      const Vs = entities.map((e) => matvec(e.slice(0, 8).map(symlog), w.ent_wv));
      const scores = Ks.map((K) => K.reduce((s, v, j) => s + v * q[j], 0) * scale);
      const att = softmax(scores);
      const pooled = new Array(q.length).fill(0);
      for (let m = 0; m < att.length; m++) {
        for (let j = 0; j < pooled.length; j++) pooled[j] += att[m] * Vs[m][j];
      }
      const delta = matvec(pooled, w.ent_wo).map((v) => 0.5 * Math.tanh(v));
      ctx = ctx.map((v, i) => v + delta[i]);
    }

    // 2. 16-unit GRU step
    const xh = ctx.concat(this.h);
    const z = matvec(xh, w.gru_wz, w.gru_bz).map(sigmoid);
    const r = matvec(xh, w.gru_wr, w.gru_br).map(sigmoid);
    const xr = ctx.concat(this.h.map((v, i) => v * r[i]));
    const ht = matvec(xr, w.gru_wh, w.gru_bh).map(Math.tanh);
    this.h = this.h.map((v, i) => (1 - z[i]) * v + z[i] * ht[i]);

    // 3. Build 32-feature menu + RMSNorm + Top-2 MoE
    const maxB = Math.max(...bases);
    const meanB = bases.reduce((a, b) => a + b, 0) / k;
    const stdB = Math.sqrt(bases.reduce((a, b) => a + (b - meanB) ** 2, 0) / k);
    const order = bases.map((_, i) => i).sort((a, b) => bases[b] - bases[a]);
    const ranks = new Array(k);
    order.forEach((idx, rIdx) => { ranks[idx] = rIdx / Math.max(1, k - 1); });

    const gateIn = ctx.map(symlog).concat(this.h);
    const gates = softmax(matvec(gateIn, w.gate_w, w.gate_b));
    const top2 = gates.map((g, i) => [g, i]).sort((a, b) => b[0] - a[0]).slice(0, 2);
    const gNorm = top2[0][0] + top2[1][0] || 1e-6;

    const logits = new Array(k);
    const embs = new Array(k);
    for (let i = 0; i < k; i++) {
      const ex = extras[i];
      const m = [
        Math.tanh(bases[i] / 2),
        Math.tanh((bases[i] - maxB) / 1.5),
        Math.tanh((bases[i] - meanB) / Math.max(0.25, stdB + 0.25)),
        1 - 2 * ranks[i],
        i === order[0] ? 1 : 0,
        k > 1 && i === order[1] ? 1 : 0,
        Math.tanh(k / 10),
        ex[0], ex[1], ex[2], ex[3], ex[4], ex[5], ex[6],
        ...ctx,
        ...ex.slice(0, 12),
      ].map(symlog);
      const x0 = m.concat(this.h);
      const rms = Math.sqrt(x0.reduce((s, v) => s + v * v, 0) / x0.length + 1e-4);
      const inv = 1 / Math.max(1, rms);
      const xn = x0.map((v) => v * inv);

      const a2Mix = new Array(w.w_pol.length).fill(0);
      for (const [gVal, e] of top2) {
        const a1 = matvec(xn, w[`ew1_${e}`], w[`eb1_${e}`]).map(Math.tanh);
        const a2 = matvec(a1, w[`ew2_${e}`], w[`eb2_${e}`]).map((v, j) => Math.tanh(v) + 0.5 * a1[j]);
        const wt = gVal / gNorm;
        for (let j = 0; j < a2.length; j++) a2Mix[j] += wt * a2[j];
      }
      embs[i] = a2Mix;
      const polRes = a2Mix.reduce((s, v, j) => s + v * w.w_pol[j], 0) + m.reduce((s, v, j) => s + v * w.w_lin[j], 0);
      logits[i] = bases[i] + 0.65 * polRes;
    }

    const probs = softmax(logits);
    const chosen = probs.indexOf(Math.max(...probs));
    let holdTicks = 4;
    if (w.w_hold) {
      const hProbs = softmax(matvec(embs[chosen], w.w_hold, w.b_hold));
      holdTicks = HOLD_BUCKETS[hProbs.indexOf(Math.max(...hProbs))];
    }
    return { action: chosen, hold_ticks: holdTicks, probs };
  }
}
