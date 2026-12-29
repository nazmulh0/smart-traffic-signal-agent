"use strict";

const PHASE_NAMES = ["NS-Straight", "NS-Turn", "EW-Straight", "EW-Turn"];
const PHASE_SHORT = ["NS-Str", "NS-Turn", "EW-Str", "EW-Turn"];
const PHASE_LANES = [
  [0, 2],
  [1, 3],
  [4, 6],
  [5, 7],
];

const AGENT_LABELS = {
  q_learning: "Q-Learning (4-phase RL)",
  mlp: "MLP (backpropagation)",
  decision_tree: "Decision tree (CART)",
  perceptron: "Perceptron (linear)",
  fixed: "Fixed 4-phase (5/2/5/2)",
};

const SCENARIO_LABELS = {
  hangzhou_07h: "Hangzhou 07:00 (1,848 veh, 274 turn)",
  hangzhou_08h: "Hangzhou 08:00 (2,231 veh, 333 turn)",
  hangzhou_10h: "Hangzhou 10:00 (2,021 veh, unseen)",
  cologne1: "Cologne 1 (2,011 veh, 1,098 turn)",
};

const GAP_LABELS = ["0–2", "3–6", "7+"];
const REDUCED_MOTION = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

let APP_DATA = { metrics: null, models: null };
let SIM_STATE = {
  traceA: [],
  traceB: [],
  step: 90,
  playing: false,
  lastTick: 0,
  rafId: null,
  interp: 1,
};

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randNormal(rng) {
  return Math.sqrt(-2 * Math.log(Math.max(rng(), 1e-12))) * Math.cos(2 * Math.PI * rng());
}

/* ---------- Exact Exported Python Model Inference ---------- */
function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i += 1) s += a[i] * b[i];
  return s;
}

function softmax(logits) {
  const maxL = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxL));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

function predictPerceptron(model, x) {
  const { weights, bias, classes } = model;
  if (classes.length === 2) {
    return { cls: dot(weights[0], x) + bias[0] >= 0 ? classes[1] : classes[0], probs: null };
  }
  let bestIdx = 0;
  let bestScore = -Infinity;
  for (let m = 0; m < weights.length; m += 1) {
    const s = dot(weights[m], x) + bias[m];
    if (s > bestScore) {
      bestScore = s;
      bestIdx = m;
    }
  }
  return { cls: classes[bestIdx], probs: null };
}

function predictTree(model, x) {
  let cur = model.root;
  while (cur.left && cur.right) cur = x[cur.feature_idx] <= cur.threshold ? cur.left : cur.right;
  const total = Math.max(cur.counts.reduce((a, b) => a + b, 0), 1);
  const probs = cur.counts.map((c) => c / total);
  let bestIdx = 0;
  for (let i = 1; i < probs.length; i += 1) if (probs[i] > probs[bestIdx]) bestIdx = i;
  return { cls: model.classes[bestIdx], probs };
}

function predictMLP(model, x) {
  let cur = x;
  const nLayers = model.weights.length;
  for (let l = 0; l < nLayers; l += 1) {
    const W = model.weights[l];
    const b = model.biases[l][0];
    const out = new Array(b.length);
    for (let j = 0; j < b.length; j += 1) {
      let s = b[j];
      for (let i = 0; i < cur.length; i += 1) s += cur[i] * W[i][j];
      out[j] = l < nLayers - 1 ? (model.activation === "tanh" ? Math.tanh(s) : Math.max(0, s)) : s;
    }
    cur = out;
  }
  const probs = softmax(cur);
  let bestIdx = 0;
  for (let i = 1; i < probs.length; i += 1) if (probs[i] > probs[bestIdx]) bestIdx = i;
  return { cls: model.classes[bestIdx], probs };
}

function normalize(vec, mean, std) {
  return vec.map((v, i) => (v - mean[i]) / std[i]);
}

/* ---------- 4-Phase, 8-Lane Real LibSignal Replay (Exact Parity with src/rl/env.py) ---------- */
function phaseLoads(q) {
  return [q[0] + q[2], q[1] + q[3], q[4] + q[6], q[5] + q[7]];
}

function encodeState(state) {
  const loads = phaseLoads(state.queues);
  let dom = 0;
  for (let i = 1; i < 4; i += 1) if (loads[i] > loads[dom]) dom = i;
  const cur = loads[state.phase];
  const empty = cur <= 1 ? 1 : 0;
  const gap = loads[dom] - cur;
  const gapB = gap <= 2 ? 0 : gap <= 6 ? 1 : 2;
  return ((state.phase * 4 + dom) * 2 + empty) * 3 + gapB;
}

function chooseAction(agentKey, state) {
  const durations = [5, 2, 5, 2];
  if (agentKey === "fixed") return state.hold >= durations[state.phase] ? (state.phase + 1) % 4 : state.phase;
  if (state.hold < 2) return state.phase;

  if (agentKey === "q_learning") {
    const s = encodeState(state);
    const qVals = APP_DATA.models.q_agent.q_table[s];
    let bestA = 0;
    for (let a = 1; a < 4; a += 1) if (qVals[a] > qVals[bestA]) bestA = a;
    return bestA;
  }

  const clones = APP_DATA.models.controller_clones;
  const loads = phaseLoads(state.queues);
  const raw = [...state.queues, ...loads, state.phase, state.hold];
  const x = normalize(raw, clones.mean, clones.std);
  if (agentKey === "mlp") return predictMLP(clones.mlp, x).cls;
  if (agentKey === "decision_tree") return predictTree(clones.decision_tree, x).cls;
  return predictPerceptron(clones.perceptron, x).cls;
}

function runRealEpisode(agentKey, scenario) {
  const arrivals = APP_DATA.models.arrivals[scenario];
  const maxQueue = 25;
  const state = { queues: [0, 0, 0, 0, 0, 0, 0, 0], phase: 0, hold: 0 };

  let waitSum = 0;
  let totalServed = 0;
  let totalOverflow = 0;
  let totalSwitches = 0;
  let peakQ = 0;
  const trace = [];

  for (let tick = 0; tick < arrivals.length; tick += 1) {
    const arr = arrivals[tick];
    const action = chooseAction(agentKey, state);
    let switched = false;
    if (action !== state.phase && state.hold >= 2) {
      state.phase = action;
      state.hold = 0;
      switched = true;
      totalSwitches += 1;
    } else {
      state.hold += 1;
    }

    const isTurn = state.phase === 1 || state.phase === 3;
    const baseRate = isTurn ? 5 : 8;
    const loss = isTurn ? 1 : 2;
    const effRate = switched ? Math.max(0, baseRate - loss) : baseRate;
    let served = 0;
    const servedPair = [0, 0];
    PHASE_LANES[state.phase].forEach((lane, idx) => {
      const depart = Math.min(state.queues[lane], effRate);
      state.queues[lane] -= depart;
      servedPair[idx] = depart;
      served += depart;
    });

    let overflow = 0;
    let totalQ = 0;
    for (let lane = 0; lane < 8; lane += 1) {
      const next = state.queues[lane] + arr[lane];
      if (next > maxQueue) {
        overflow += next - maxQueue;
        state.queues[lane] = maxQueue;
      } else {
        state.queues[lane] = next;
      }
      totalQ += state.queues[lane];
    }

    waitSum += totalQ;
    totalServed += served;
    totalOverflow += overflow;
    peakQ = Math.max(peakQ, totalQ);

    trace.push({
      tick,
      queues: state.queues.slice(),
      phase: state.phase,
      switched,
      served,
      servedPair,
      overflow,
      totalOverflow,
      totalQ,
      avgWait: waitSum / Math.max(totalServed + totalQ, 1),
      peakQ,
      totalServed,
      totalSwitches,
    });
  }
  return trace;
}

/* ---------- Bangladesh Left-Hand Traffic (LHT) 8-Lane Canvas Renderer ---------- */
function quadPoint(p0, p1, p2, t) {
  const mt = 1 - t;
  return [
    mt * mt * p0[0] + 2 * mt * t * p1[0] + t * t * p2[0],
    mt * mt * p0[1] + 2 * mt * t * p1[1] + t * t * p2[1],
  ];
}

function quadAngle(p0, p1, p2, t) {
  const mt = 1 - t;
  const dx = 2 * mt * (p1[0] - p0[0]) + 2 * t * (p2[0] - p1[0]);
  const dy = 2 * mt * (p1[1] - p0[1]) + 2 * t * (p2[1] - p1[1]);
  return Math.atan2(dy, dx);
}

function drawOrientedCar(ctx, cx, cy, angle, color, length = 12, width = 8.5) {
  // Draws a vehicle centered at (cx, cy) with front windshield facing +x in local space.
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(angle);
  ctx.fillStyle = "rgba(0,0,0,0.28)";
  ctx.beginPath();
  ctx.roundRect(-length / 2 + 0.8, -width / 2 + 1.2, length, width, 3);
  ctx.fill();
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.roundRect(-length / 2, -width / 2, length, width, 3);
  ctx.fill();
  ctx.fillStyle = "rgba(255,255,255,0.48)";
  ctx.beginPath();
  ctx.roundRect(length * 0.08, -width / 2 + 1.6, length * 0.28, width - 3.2, 1.5);
  ctx.fill();
  ctx.restore();
}

function setupHiDPI(canvas, logicalW, logicalH) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== logicalW * dpr || canvas.height !== logicalH * dpr) {
    canvas.width = logicalW * dpr;
    canvas.height = logicalH * dpr;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

function drawIntersection(canvas, cur, prev, t) {
  const w = 420;
  const h = 420;
  const ctx = setupHiDPI(canvas, w, h);
  ctx.clearRect(0, 0, w, h);

  // Calm Apple cool-grey surroundings with soft recessed blocks
  ctx.fillStyle = "#eceef2";
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "#e1e4ea";
  for (const [bx, by, bw, bh] of [
    [14, 14, 114, 114],
    [292, 14, 114, 114],
    [14, 292, 114, 114],
    [292, 292, 114, 114],
  ]) {
    ctx.beginPath();
    ctx.roundRect(bx, by, bw, bh, 16);
    ctx.fill();
  }

  // Deep graphite asphalt roadway (center 210, width 136 -> [142, 278])
  ctx.fillStyle = "#2c2c2e";
  ctx.fillRect(142, 0, 136, h);
  ctx.fillRect(0, 142, w, 136);
  ctx.fillStyle = "#1c1c1e";
  ctx.fillRect(142, 142, 136, 136);

  // Solid center medians separating opposing LHT directions
  ctx.strokeStyle = "rgba(255,255,255,0.82)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(210, 0); ctx.lineTo(210, 132);
  ctx.moveTo(210, 288); ctx.lineTo(210, h);
  ctx.moveTo(0, 210); ctx.lineTo(132, 210);
  ctx.moveTo(288, 210); ctx.lineTo(w, 210);
  ctx.stroke();

  // Subtle dashed lane dividers between Straight (outer left) and Protected Turn (inner)
  ctx.strokeStyle = "rgba(255,255,255,0.34)";
  ctx.lineWidth = 1.4;
  ctx.setLineDash([6, 7]);
  ctx.beginPath();
  ctx.moveTo(244, 0); ctx.lineTo(244, 132);
  ctx.moveTo(176, 288); ctx.lineTo(176, h);
  ctx.moveTo(288, 244); ctx.lineTo(w, 244);
  ctx.moveTo(0, 176); ctx.lineTo(132, 176);
  ctx.stroke();
  ctx.setLineDash([]);

  // Minimal painted LHT directional glyphs
  ctx.fillStyle = "rgba(255,255,255,0.38)";
  ctx.font = '600 13px -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif';
  ctx.textAlign = "center";
  ctx.fillText("↓", 261, 30); ctx.fillText("↙", 227, 30);
  ctx.fillText("↑", 159, 398); ctx.fillText("↗", 193, 398);
  ctx.fillText("←", 394, 265); ctx.fillText("↖", 394, 232);
  ctx.fillText("→", 26, 163); ctx.fillText("↘", 26, 196);

  // Stop-line crosswalk ticks
  ctx.fillStyle = "rgba(255,255,255,0.62)";
  for (let i = 0; i < 6; i += 1) {
    ctx.fillRect(150 + i * 21, 133, 12, 6);
    ctx.fillRect(150 + i * 21, 281, 12, 6);
    ctx.fillRect(133, 150 + i * 21, 6, 12);
    ctx.fillRect(281, 150 + i * 21, 6, 12);
  }

  // Signal lamps with soft optical halo when active
  const p = cur.phase;
  const lamp = (x, y, on, color, glow) => {
    const activeColor = cur.switched && t < 0.45 ? "#ff9f0a" : color;
    if (on) {
      const grad = ctx.createRadialGradient(x, y, 2, x, y, 14);
      grad.addColorStop(0, cur.switched && t < 0.45 ? "rgba(255,159,10,0.42)" : glow);
      grad.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(x, y, 14, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = on ? activeColor : "#ff453a";
    ctx.beginPath();
    ctx.arc(x, y, 5.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#1c1c1e";
    ctx.lineWidth = 1.8;
    ctx.stroke();
  };
  lamp(261, 136, p === 0, "#30d158", "rgba(48,209,88,0.42)");
  lamp(227, 136, p === 1, "#ff9f0a", "rgba(255,159,10,0.42)");
  lamp(159, 284, p === 0, "#30d158", "rgba(48,209,88,0.42)");
  lamp(193, 284, p === 1, "#ff9f0a", "rgba(255,159,10,0.42)");
  lamp(284, 261, p === 2, "#30d158", "rgba(48,209,88,0.42)");
  lamp(284, 227, p === 3, "#ff9f0a", "rgba(255,159,10,0.42)");
  lamp(136, 159, p === 2, "#30d158", "rgba(48,209,88,0.42)");
  lamp(136, 193, p === 3, "#ff9f0a", "rgba(255,159,10,0.42)");

  // Oriented queued vehicles (angle points toward exact travel direction in LHT)
  const lerpQ = (idx) => {
    const a = prev ? prev.queues[idx] : cur.queues[idx];
    return a + (cur.queues[idx] - a) * t;
  };
  const icons = (q) => Math.min(7, Math.ceil(q / 3));
  const A_SOUTH = Math.PI / 2;
  const A_NORTH = -Math.PI / 2;
  const A_WEST = Math.PI;
  const A_EAST = 0;

  for (let i = 0; i < icons(lerpQ(0)); i += 1) drawOrientedCar(ctx, 261, 122 - i * 13.5, A_SOUTH, "#0a84ff");
  for (let i = 0; i < icons(lerpQ(1)); i += 1) drawOrientedCar(ctx, 227, 122 - i * 13.5, A_SOUTH, "#af52de");
  for (let i = 0; i < icons(lerpQ(2)); i += 1) drawOrientedCar(ctx, 159, 298 + i * 13.5, A_NORTH, "#0a84ff");
  for (let i = 0; i < icons(lerpQ(3)); i += 1) drawOrientedCar(ctx, 193, 298 + i * 13.5, A_NORTH, "#af52de");
  for (let i = 0; i < icons(lerpQ(4)); i += 1) drawOrientedCar(ctx, 298 + i * 13.5, 261, A_WEST, "#ff9f0a");
  for (let i = 0; i < icons(lerpQ(5)); i += 1) drawOrientedCar(ctx, 298 + i * 13.5, 227, A_WEST, "#af52de");
  for (let i = 0; i < icons(lerpQ(6)); i += 1) drawOrientedCar(ctx, 122 - i * 13.5, 159, A_EAST, "#ff9f0a");
  for (let i = 0; i < icons(lerpQ(7)); i += 1) drawOrientedCar(ctx, 122 - i * 13.5, 193, A_EAST, "#af52de");

  // Pass-through cars animate ONLY on the exact lane(s) that actually discharged this tick.
  if (!cur.switched) {
    const [d0, d1] = cur.servedPair;
    if (p === 0) {
      if (d0 > 0) drawOrientedCar(ctx, 261, 130 + t * 172, A_SOUTH, "#64d2ff");
      if (d1 > 0) drawOrientedCar(ctx, 159, 290 - t * 172, A_NORTH, "#64d2ff");
    } else if (p === 1) {
      if (d0 > 0) {
        const p0 = [227, 130], p1 = [227, 255], p2 = [122, 261];
        const [x, y] = quadPoint(p0, p1, p2, t);
        drawOrientedCar(ctx, x, y, quadAngle(p0, p1, p2, t), "#bf5af2");
      }
      if (d1 > 0) {
        const p0 = [193, 290], p1 = [193, 165], p2 = [298, 159];
        const [x, y] = quadPoint(p0, p1, p2, t);
        drawOrientedCar(ctx, x, y, quadAngle(p0, p1, p2, t), "#bf5af2");
      }
    } else if (p === 2) {
      if (d0 > 0) drawOrientedCar(ctx, 290 - t * 172, 261, A_WEST, "#ffd60a");
      if (d1 > 0) drawOrientedCar(ctx, 130 + t * 172, 159, A_EAST, "#ffd60a");
    } else {
      if (d0 > 0) {
        const p0 = [290, 227], p1 = [165, 227], p2 = [159, 122];
        const [x, y] = quadPoint(p0, p1, p2, t);
        drawOrientedCar(ctx, x, y, quadAngle(p0, p1, p2, t), "#bf5af2");
      }
      if (d1 > 0) {
        const p0 = [130, 193], p1 = [255, 193], p2 = [261, 298];
        const [x, y] = quadPoint(p0, p1, p2, t);
        drawOrientedCar(ctx, x, y, quadAngle(p0, p1, p2, t), "#bf5af2");
      }
    }
  }

  // Minimal center phase label inside the dark box
  ctx.fillStyle = "rgba(255,255,255,0.92)";
  ctx.font = '600 11px ui-monospace, "SF Mono", Menlo, monospace';
  ctx.textAlign = "center";
  ctx.fillText(PHASE_NAMES[p].toUpperCase(), 210, 206);
  ctx.font = '500 10.5px ui-monospace, "SF Mono", Menlo, monospace';
  ctx.fillStyle = "rgba(255,255,255,0.58)";
  ctx.fillText(`Queue ${cur.totalQ}`, 210, 223);

  // Soft frosted-white corner badges with subtle hairline
  const badge = (x, y, text) => {
    ctx.fillStyle = "rgba(255,255,255,0.9)";
    ctx.strokeStyle = "rgba(0,0,0,0.08)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(x - 47, y - 12, 94, 24, 12);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#1d1d1f";
    ctx.font = '600 10.5px ui-monospace, "SF Mono", Menlo, monospace';
    ctx.textAlign = "center";
    ctx.fillText(text, x, y + 3.5);
  };
  badge(349, 44, `N S:${cur.queues[0]} T:${cur.queues[1]}`);
  badge(71, 376, `S S:${cur.queues[2]} T:${cur.queues[3]}`);
  badge(71, 44, `W S:${cur.queues[6]} T:${cur.queues[7]}`);
  badge(349, 376, `E S:${cur.queues[4]} T:${cur.queues[5]}`);
}

function drawQueueChart() {
  const canvas = document.getElementById("chart-queues");
  const w = 1040;
  const h = 210;
  const ctx = setupHiDPI(canvas, w, h);
  const pad = { l: 40, r: 16, t: 14, b: 26 };
  ctx.clearRect(0, 0, w, h);

  const a = SIM_STATE.traceA;
  const b = SIM_STATE.traceB;
  if (!a.length) return;
  const maxQ = Math.max(10, ...a.map((d) => d.totalQ), ...b.map((d) => d.totalQ));
  const xPos = (i) => pad.l + (i / (a.length - 1)) * (w - pad.l - pad.r);
  const yPos = (v) => pad.t + (1 - v / maxQ) * (h - pad.t - pad.b);

  ctx.strokeStyle = "rgba(0,0,0,0.06)";
  ctx.lineWidth = 1;
  ctx.font = '500 10.5px ui-monospace, "SF Mono", Menlo, monospace';
  ctx.fillStyle = "#86868b";
  for (let k = 0; k <= 4; k += 1) {
    const val = (maxQ * k) / 4;
    const y = yPos(val);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(Math.round(val), pad.l - 8, y + 3.5);
  }
  for (let min = 0; min <= 60; min += 10) {
    ctx.textAlign = "center";
    ctx.fillText(`${String(min).padStart(2, "0")}:00`, xPos(Math.min(a.length - 1, min * 4)), h - 6);
  }

  // Right agent subtle slate line
  ctx.strokeStyle = "#8e8e93";
  ctx.lineWidth = 1.9;
  ctx.beginPath();
  b.forEach((d, i) => (i === 0 ? ctx.moveTo(xPos(i), yPos(d.totalQ)) : ctx.lineTo(xPos(i), yPos(d.totalQ))));
  ctx.stroke();

  // Left agent Apple Blue line with delicate gradient fill
  const area = ctx.createLinearGradient(0, pad.t, 0, h - pad.b);
  area.addColorStop(0, "rgba(0,113,227,0.14)");
  area.addColorStop(1, "rgba(0,113,227,0)");
  ctx.fillStyle = area;
  ctx.beginPath();
  ctx.moveTo(xPos(0), h - pad.b);
  a.forEach((d, i) => ctx.lineTo(xPos(i), yPos(d.totalQ)));
  ctx.lineTo(xPos(a.length - 1), h - pad.b);
  ctx.closePath();
  ctx.fill();

  ctx.strokeStyle = "#0071e3";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  a.forEach((d, i) => (i === 0 ? ctx.moveTo(xPos(i), yPos(d.totalQ)) : ctx.lineTo(xPos(i), yPos(d.totalQ))));
  ctx.stroke();

  const cx = xPos(SIM_STATE.step);
  ctx.strokeStyle = "rgba(29,29,31,0.5)";
  ctx.lineWidth = 1.4;
  ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.moveTo(cx, pad.t); ctx.lineTo(cx, h - pad.b); ctx.stroke();
  ctx.setLineDash([]);
}

let LAST_HUD_STEP = -1;

function updateEpisodeKPIs() {
  const endA = SIM_STATE.traceA[SIM_STATE.traceA.length - 1];
  const endB = SIM_STATE.traceB[SIM_STATE.traceB.length - 1];
  if (!endA || !endB) return;
  const delta = ((endB.avgWait - endA.avgWait) / Math.max(endB.avgWait, 1e-6)) * 100;
  document.getElementById("m-wait-a").textContent = endA.avgWait.toFixed(2);
  document.getElementById("m-wait-b").textContent = endB.avgWait.toFixed(2);
  const deltaEl = document.getElementById("m-wait-delta");
  deltaEl.textContent =
    delta >= 0 ? `${delta.toFixed(1)}% lower wait than B` : `${Math.abs(delta).toFixed(1)}% higher wait than B`;
  deltaEl.className = `kpi-note ${delta >= 0 ? "good" : "bad"}`;

  document.getElementById("m-peak").textContent = `${endA.peakQ} vs ${endB.peakQ}`;
  document.getElementById("m-served").textContent = `${endA.totalServed} vs ${endB.totalServed}`;
  document.getElementById("m-switches").textContent =
    `Overflow ${endA.totalOverflow}/${endB.totalOverflow} · Switches ${endA.totalSwitches}/${endB.totalSwitches}`;
}

function renderSimFrame(forceChart = false) {
  const i = SIM_STATE.step;
  const curA = SIM_STATE.traceA[i];
  const prevA = i > 0 ? SIM_STATE.traceA[i - 1] : curA;
  const curB = SIM_STATE.traceB[i];
  const prevB = i > 0 ? SIM_STATE.traceB[i - 1] : curB;
  if (!curA || !curB) return;

  drawIntersection(document.getElementById("canvas-a"), curA, prevA, SIM_STATE.interp);
  drawIntersection(document.getElementById("canvas-b"), curB, prevB, SIM_STATE.interp);

  if (!forceChart && i === LAST_HUD_STEP) return;
  LAST_HUD_STEP = i;

  const badgeA = document.getElementById("badge-a");
  badgeA.textContent = PHASE_NAMES[curA.phase];
  badgeA.className = `phase-pill ${curA.phase === 1 || curA.phase === 3 ? "ew" : ""}`;
  const badgeB = document.getElementById("badge-b");
  badgeB.textContent = PHASE_NAMES[curB.phase];
  badgeB.className = `phase-pill ${curB.phase === 1 || curB.phase === 3 ? "ew" : ""}`;

  document.getElementById("stats-a").textContent =
    `Wait: ${curA.avgWait.toFixed(2)} | Peak: ${curA.peakQ} | Served: ${curA.totalServed} | Overflow: ${curA.totalOverflow}`;
  document.getElementById("stats-b").textContent =
    `Wait: ${curB.avgWait.toFixed(2)} | Peak: ${curB.peakQ} | Served: ${curB.totalServed} | Overflow: ${curB.totalOverflow}`;

  const totalSec = curA.tick * 15;
  document.getElementById("sim-clock").textContent =
    `Min ${String(Math.floor(totalSec / 60)).padStart(2, "0")}:${String(totalSec % 60).padStart(2, "0")} · ${i + 1}/${SIM_STATE.traceA.length}`;
  document.getElementById("sim-scrubber").value = String(i);
  drawQueueChart();
}

function rebuildSimulation() {
  const scenario = document.getElementById("sim-scenario").value;
  const agentA = document.getElementById("sim-agent-a").value;
  const agentB = document.getElementById("sim-agent-b").value;

  SIM_STATE.traceA = runRealEpisode(agentA, scenario);
  SIM_STATE.traceB = runRealEpisode(agentB, scenario);
  SIM_STATE.interp = 1;
  LAST_HUD_STEP = -1;
  document.getElementById("label-a").textContent = AGENT_LABELS[agentA];
  document.getElementById("label-b").textContent = AGENT_LABELS[agentB];
  document.getElementById("legend-a").textContent = AGENT_LABELS[agentA];
  document.getElementById("legend-b").textContent = AGENT_LABELS[agentB];
  updateEpisodeKPIs();
  renderSimFrame(true);
}

function simLoop(ts) {
  if (!SIM_STATE.playing) return;
  const speed = Number(document.getElementById("sim-speed").value) || 2;
  const stepMs = 460 / speed;
  if (!SIM_STATE.lastTick) SIM_STATE.lastTick = ts;
  const elapsed = ts - SIM_STATE.lastTick;

  if (elapsed >= stepMs) {
    SIM_STATE.lastTick = ts;
    SIM_STATE.step = (SIM_STATE.step + 1) % SIM_STATE.traceA.length;
    SIM_STATE.interp = REDUCED_MOTION ? 1 : 0;
  } else {
    SIM_STATE.interp = REDUCED_MOTION ? 1 : Math.min(1, elapsed / stepMs);
  }
  renderSimFrame();
  SIM_STATE.rafId = requestAnimationFrame(simLoop);
}

/* ---------- Tab 2: Browser-Side Linear vs Nonlinear ---------- */
function generate2D(kind, noise, seed = 42) {
  const rng = mulberry32(seed);
  const pts = [];
  if (kind === "linear") {
    for (let i = 0; i < 240; i += 1) {
      let x = randNormal(rng), y = randNormal(rng);
      const label = x + 0.8 * y > 0 ? 1 : 0;
      x += label ? 0.5 : -0.5; y += label ? 0.4 : -0.4;
      pts.push({ x, y, label });
    }
  } else if (kind === "xor") {
    const centers = [[-1, -1, 0], [1, 1, 0], [-1, 1, 1], [1, -1, 1]];
    for (let i = 0; i < 240; i += 1) {
      const [cx, cy, label] = centers[i % 4];
      pts.push({ x: cx + randNormal(rng) * Math.max(noise * 2.2, 0.14), y: cy + randNormal(rng) * Math.max(noise * 2.2, 0.14), label });
    }
  } else {
    for (let i = 0; i < 240; i += 1) {
      const inner = i < 120;
      const a = rng() * Math.PI * 2;
      const r = (inner ? 0.65 : 1.55) + randNormal(rng) * noise * 0.65;
      pts.push({ x: r * Math.cos(a), y: r * Math.sin(a), label: inner ? 0 : 1 });
    }
  }
  for (let i = pts.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1));
    [pts[i], pts[j]] = [pts[j], pts[i]];
  }
  const split = Math.floor(pts.length * 0.75);
  return { train: pts.slice(0, split), test: pts.slice(split) };
}

function trainJSPerceptron(train, epochs = 40) {
  let w0 = 0, w1 = 0, b = 0, best = { w0: 0, w1: 0, b: 0, err: Infinity };
  const errHist = [];
  for (let ep = 0; ep < epochs; ep += 1) {
    let errs = 0;
    for (const p of train) {
      const y = p.label === 1 ? 1 : -1;
      if (y * (w0 * p.x + w1 * p.y + b) <= 0) {
        w0 += 0.05 * y * p.x; w1 += 0.05 * y * p.y; b += 0.05 * y; errs += 1;
      }
    }
    errHist.push(errs);
    if (errs < best.err) best = { w0, w1, b, err: errs };
    if (errs === 0) break;
  }
  return { predict: (x, y) => (best.w0 * x + best.w1 * y + best.b >= 0 ? 1 : 0), errHist };
}

function gini(counts) {
  const total = counts[0] + counts[1];
  if (total <= 0) return 0;
  return 1 - (counts[0] / total) ** 2 - (counts[1] / total) ** 2;
}

function fitJSTree(rows, depth = 0, maxDepth = 5) {
  const counts = [0, 0];
  for (const r of rows) counts[r.label] += 1;
  const pred = counts[1] > counts[0] ? 1 : 0;
  if (depth >= maxDepth || rows.length < 6 || !counts[0] || !counts[1]) return { leaf: true, pred };
  const parentG = gini(counts);
  let best = { gain: 0, key: null, thr: 0 };
  for (const key of ["x", "y"]) {
    const vals = rows.map((r) => r[key]).sort((a, b) => a - b);
    for (let i = 0; i < vals.length - 1; i += 3) {
      const thr = 0.5 * (vals[i] + vals[i + 1]);
      const lc = [0, 0], rc = [0, 0];
      for (const r of rows) (r[key] <= thr ? lc : rc)[r.label] += 1;
      const nL = lc[0] + lc[1], nR = rc[0] + rc[1];
      if (!nL || !nR) continue;
      const gain = parentG - (nL / rows.length) * gini(lc) - (nR / rows.length) * gini(rc);
      if (gain > best.gain) best = { gain, key, thr };
    }
  }
  if (!best.key) return { leaf: true, pred };
  return {
    leaf: false, key: best.key, thr: best.thr,
    left: fitJSTree(rows.filter((r) => r[best.key] <= best.thr), depth + 1, maxDepth),
    right: fitJSTree(rows.filter((r) => r[best.key] > best.thr), depth + 1, maxDepth),
  };
}

function predictJSTree(node, x, y) {
  let cur = node;
  while (!cur.leaf) cur = (cur.key === "x" ? x : y) <= cur.thr ? cur.left : cur.right;
  return cur.pred;
}

function trainJSMLP(train, hidden = 16, epochs = 260) {
  const rng = mulberry32(42);
  const s1 = Math.sqrt(2 / (2 + hidden)), s2 = Math.sqrt(2 / (hidden + 1));
  const W1 = Array.from({ length: 2 }, () => Array.from({ length: hidden }, () => randNormal(rng) * s1));
  const b1 = new Array(hidden).fill(0);
  const W2 = Array.from({ length: hidden }, () => randNormal(rng) * s2);
  let b2 = 0;
  const vW1 = W1.map((row) => row.map(() => 0));
  const vb1 = new Array(hidden).fill(0);
  const vW2 = new Array(hidden).fill(0);
  let vb2 = 0;
  const lr = 0.8, momentum = 0.85, lossHist = [], n = train.length;
  for (let ep = 0; ep < epochs; ep += 1) {
    const gW1 = Array.from({ length: 2 }, () => new Array(hidden).fill(0));
    const gb1 = new Array(hidden).fill(0), gW2 = new Array(hidden).fill(0);
    let gb2 = 0, loss = 0;
    for (const p of train) {
      const h = new Array(hidden);
      let z2 = b2;
      for (let j = 0; j < hidden; j += 1) {
        h[j] = Math.tanh(p.x * W1[0][j] + p.y * W1[1][j] + b1[j]);
        z2 += h[j] * W2[j];
      }
      const prob = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z2))));
      const clip = Math.max(1e-7, Math.min(1 - 1e-7, prob));
      loss += -(p.label * Math.log(clip) + (1 - p.label) * Math.log(1 - clip));
      const dz2 = (prob - p.label) / n;
      gb2 += dz2;
      for (let j = 0; j < hidden; j += 1) {
        gW2[j] += dz2 * h[j];
        const dz1 = dz2 * W2[j] * (1 - h[j] * h[j]);
        gb1[j] += dz1; gW1[0][j] += dz1 * p.x; gW1[1][j] += dz1 * p.y;
      }
    }
    for (let j = 0; j < hidden; j += 1) {
      vW2[j] = momentum * vW2[j] - lr * gW2[j]; W2[j] += vW2[j];
      vb1[j] = momentum * vb1[j] - lr * gb1[j]; b1[j] += vb1[j];
      vW1[0][j] = momentum * vW1[0][j] - lr * gW1[0][j]; W1[0][j] += vW1[0][j];
      vW1[1][j] = momentum * vW1[1][j] - lr * gW1[1][j]; W1[1][j] += vW1[1][j];
    }
    vb2 = momentum * vb2 - lr * gb2; b2 += vb2;
    lossHist.push(loss / n);
  }
  return {
    predict: (x, y) => {
      let z2 = b2;
      for (let j = 0; j < hidden; j += 1) z2 += Math.tanh(x * W1[0][j] + y * W1[1][j] + b1[j]) * W2[j];
      return z2 >= 0 ? 1 : 0;
    },
    lossHist,
  };
}

function drawBoundaryCanvas(canvas, testPts, predictFn) {
  const w = 320, h = 270;
  const ctx = setupHiDPI(canvas, w, h);
  for (let py = 0; py < h; py += 4) {
    const y = 2.4 - (py / h) * 4.8;
    for (let px = 0; px < w; px += 4) {
      ctx.fillStyle = predictFn(-2.4 + (px / w) * 4.8, y) === 1 ? "rgba(255,149,0,0.16)" : "rgba(0,113,227,0.14)";
      ctx.fillRect(px, py, 4, 4);
    }
  }
  for (const p of testPts) {
    ctx.beginPath();
    ctx.arc(((p.x + 2.4) / 4.8) * w, ((2.4 - p.y) / 4.8) * h, 4.2, 0, Math.PI * 2);
    ctx.fillStyle = p.label === 1 ? "#ff6b00" : "#0071e3";
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.4;
    ctx.stroke();
  }
}

function drawSimpleLine(canvas, values, color, label) {
  const w = 480, h = 190, pad = { l: 42, r: 12, t: 12, b: 24 };
  const ctx = setupHiDPI(canvas, w, h);
  ctx.clearRect(0, 0, w, h);
  if (!values.length) return;
  const maxV = Math.max(...values, 0.1), minV = Math.min(...values, 0);
  const xPos = (i) => pad.l + (i / Math.max(values.length - 1, 1)) * (w - pad.l - pad.r);
  const yPos = (v) => pad.t + (1 - (v - minV) / Math.max(maxV - minV, 1e-6)) * (h - pad.t - pad.b);
  ctx.strokeStyle = "rgba(0,0,0,0.06)";
  ctx.font = '500 10px ui-monospace, "SF Mono", Menlo, monospace';
  ctx.fillStyle = "#86868b";
  for (let k = 0; k <= 3; k += 1) {
    const v = minV + ((maxV - minV) * k) / 3, y = yPos(v);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(v < 5 ? v.toFixed(2) : Math.round(v), pad.l - 6, y + 3.5);
  }
  ctx.textAlign = "center"; ctx.fillText(`${label} (${values.length} epochs)`, (w + pad.l) / 2, h - 6);
  ctx.strokeStyle = color; ctx.lineWidth = 2.1; ctx.beginPath();
  values.forEach((v, i) => (i === 0 ? ctx.moveTo(xPos(i), yPos(v)) : ctx.lineTo(xPos(i), yPos(v))));
  ctx.stroke();
}

function runBoundaryLab() {
  const kind = document.getElementById("b-kind").value;
  const noise = Number(document.getElementById("b-noise").value);
  const hidden = Number(document.getElementById("b-hidden").value);
  document.getElementById("b-noise-val").textContent = noise.toFixed(2);
  document.getElementById("b-hidden-val").textContent = String(hidden);

  const { train, test } = generate2D(kind, noise, 42);
  const perc = trainJSPerceptron(train);
  const tree = fitJSTree(train);
  const mlp = trainJSMLP(train, hidden);
  const score = (fn) => (test.filter((p) => fn(p.x, p.y) === p.label).length / test.length) * 100;

  drawBoundaryCanvas(document.getElementById("canvas-b-perc"), test, perc.predict);
  drawBoundaryCanvas(document.getElementById("canvas-b-tree"), test, (x, y) => predictJSTree(tree, x, y));
  drawBoundaryCanvas(document.getElementById("canvas-b-mlp"), test, mlp.predict);
  document.getElementById("acc-perc").textContent = `${score(perc.predict).toFixed(1)}%`;
  document.getElementById("acc-tree").textContent = `${score((x, y) => predictJSTree(tree, x, y)).toFixed(1)}%`;
  document.getElementById("acc-mlp").textContent = `${score(mlp.predict).toFixed(1)}%`;
  drawSimpleLine(document.getElementById("chart-mlp-loss"), mlp.lossHist, "#6d28d9", "Cross-entropy loss");
  drawSimpleLine(document.getElementById("chart-perc-err"), perc.errHist, "#d97706", "Errors / epoch");
}

/* ---------- Tab 3: Dhaka 2026 ---------- */
function renderDhakaTab() {
  const ds = APP_DATA.metrics.dataset;
  document.getElementById("dhaka-caption").textContent =
    `${ds.source} — ${ds.date_start} to ${ds.date_end} (CC BY 4.0). 81 real Dhaka roads + Overture/OSM land-use + NASA GPM IMERG rainfall.`;
  document.getElementById("dhaka-kpis").innerHTML = `
    <div class="kpi-cell"><span class="kpi-label">Dhaka corridors</span><span class="kpi-value">${ds.raw_corridors}</span><span class="kpi-note">Major roads</span></div>
    <div class="kpi-cell"><span class="kpi-label">Valid 10-min obs</span><span class="kpi-value">${ds.total_valid_obs.toLocaleString()}</span><span class="kpi-note">Apr–Jun 2026</span></div>
    <div class="kpi-cell"><span class="kpi-label">Exogenous features</span><span class="kpi-value">${ds.n_features}</span><span class="kpi-note">Zero leakage</span></div>
    <div class="kpi-cell"><span class="kpi-label">Rainy share</span><span class="kpi-value">${(ds.rainy_share * 100).toFixed(1)}%</span><span class="kpi-note">NASA GPM IMERG</span></div>
  `;

  const corrSelect = document.getElementById("p-corridor");
  corrSelect.innerHTML = Object.keys(APP_DATA.models.corridors).sort()
    .map((n) => `<option value="${n}" ${n === "Mirpur_12" ? "selected" : ""}>${n.replaceAll("_", " ")}</option>`)
    .join("");

  let html = "<thead><tr><th>Task</th><th>Model</th><th>Accuracy</th><th>Macro F1</th></tr></thead><tbody>";
  for (const [label, key] of [["Binary (Free-Flow vs Congested)", "dhaka_binary"], ["3-Class (MCI Low/Med/High)", "dhaka_multiclass"]]) {
    for (const [mKey, mName] of [["perceptron", "Perceptron"], ["decision_tree", "Decision tree"], ["mlp", "MLP (backprop)"]]) {
      const r = APP_DATA.metrics[key][mKey];
      html += `<tr class="${mKey === "mlp" ? "highlight" : ""}"><td>${label}</td><td>${mName}</td><td class="mono">${(r.accuracy * 100).toFixed(1)}%</td><td class="mono">${(r.macro_f1 * 100).toFixed(1)}%</td></tr>`;
    }
  }
  document.getElementById("dhaka-metrics-table").innerHTML = `${html}</tbody>`;
  document.getElementById("tree-rules").textContent = APP_DATA.metrics.dhaka_binary_tree_rules.join("\n");
  updatePredictor();
}

function updatePredictor() {
  const corridor = document.getElementById("p-corridor").value;
  const hour = Number(document.getElementById("p-hour").value);
  const dow = Number(document.getElementById("p-dow").value);
  const rain = Number(document.getElementById("p-rain").value);
  document.getElementById("p-hour-val").textContent = String(hour).padStart(2, "0");
  document.getElementById("p-rain-val").textContent = rain.toFixed(1);

  const raw = [
    hour, Math.sin((2 * Math.PI * hour) / 24), Math.cos((2 * Math.PI * hour) / 24),
    dow, dow === 4 || dow === 5 ? 1 : 0, rain, rain > 0 ? 1 : 0,
    ...APP_DATA.models.corridors[corridor],
  ];
  const bundle = APP_DATA.models.dhaka_multiclass;
  const x = normalize(raw, bundle.mean, bundle.std);
  const names = bundle.class_names;
  const outputs = [
    { name: "Perceptron (linear)", res: predictPerceptron(bundle.perceptron, x) },
    { name: "Decision tree (CART)", res: predictTree(bundle.decision_tree, x) },
    { name: "MLP (backpropagation)", res: predictMLP(bundle.mlp, x) },
  ];
  const tierColor = { Low: "#157f37", Medium: "#b25000", High: "#c62828" };
  document.getElementById("pred-outputs").innerHTML = outputs.map(({ name, res }) => {
    const label = names[res.cls];
    const color = tierColor[label] || "#1d1d1f";
    const probText = res.probs ? res.probs.map((p, i) => `${names[i]} ${(p * 100).toFixed(0)}%`).join(" · ") : "Linear margin output";
    return `<div class="pred-box"><div class="model-name">${name}</div><div class="pred-label" style="color:${color}">${label}</div><div class="pred-prob">${probText}</div></div>`;
  }).join("");
}

/* ---------- Tab 4: 4-Phase Policy Matrix & 96-State Q-Table ---------- */
function renderPolicyMatrix(containerId, isEmpty) {
  const el = document.getElementById(containerId);
  const agent = APP_DATA.models.q_agent;
  const gapB = 2; // Heavy queue gap >= 7
  let maxAdv = 1;
  for (let r = 0; r < 4; r += 1) {
    for (let c = 0; c < 4; c += 1) {
      const s = ((r * 4 + c) * 2 + (isEmpty ? 1 : 0)) * 3 + gapB;
      const q = agent.q_table[s];
      maxAdv = Math.max(maxAdv, Math.max(...q) - q[r]);
    }
  }

  let html = "";
  for (let r = 0; r < 4; r += 1) {
    html += `<div class="hm-axis">${PHASE_SHORT[r]}</div>`;
    for (let c = 0; c < 4; c += 1) {
      const s = ((r * 4 + c) * 2 + (isEmpty ? 1 : 0)) * 3 + gapB;
      const q = agent.q_table[s];
      let bestA = 0;
      for (let a = 1; a < 4; a += 1) if (q[a] > q[bestA]) bestA = a;
      const adv = q[bestA] - q[r];
      const alpha = 0.1 + 0.78 * Math.min(1, adv / maxAdv);
      const bg = `rgba(0,113,227,${alpha.toFixed(2)})`;
      const fg = alpha > 0.5 ? "#ffffff" : "#1d1d1f";
      const visits = agent.visit_counts[s].reduce((acc, v) => acc + v, 0);
      html += `<div class="hm-cell" style="background:${bg};color:${fg}"
        data-info="State ${s} | Cur ${PHASE_SHORT[r]} -> Best ${PHASE_SHORT[bestA]} | Adv=+${adv.toFixed(1)} | Visits=${visits}">${PHASE_SHORT[bestA]}</div>`;
    }
  }
  html += `<div class="hm-axis"></div>`;
  for (let c = 0; c < 4; c += 1) html += `<div class="hm-axis">${PHASE_SHORT[c]}</div>`;
  el.style.gridTemplateColumns = "64px repeat(4, 1fr)";
  el.innerHTML = html;
  el.querySelectorAll(".hm-cell").forEach((cell) => {
    cell.addEventListener("mouseenter", () => {
      document.getElementById("hm-readout").textContent = cell.dataset.info;
    });
  });
}

function renderQTableTab() {
  renderPolicyMatrix("hm-ns", false);
  renderPolicyMatrix("hm-ew", true);

  const im = APP_DATA.metrics.controller_imitation_accuracy;
  document.getElementById("clone-summary").textContent =
    `4-class teacher imitation — Perceptron ${(im.perceptron * 100).toFixed(1)}%, DT ${(im.decision_tree * 100).toFixed(1)}%, MLP ${(im.mlp * 100).toFixed(1)}%`;

  const bench = APP_DATA.metrics.rl_benchmarks;
  let bHtml = "<thead><tr><th>Scenario</th><th>Controller</th><th>Avg wait (15s steps)</th><th>vs Fixed</th><th>Throughput</th><th>Peak Q</th><th>Overflow</th><th>Switches</th></tr></thead><tbody>";
  for (const sc of ["hangzhou_07h", "hangzhou_08h", "hangzhou_10h", "cologne1"]) {
    const fx = bench[sc].fixed.avg_wait_mean;
    for (const mKey of ["fixed", "perceptron", "decision_tree", "mlp", "q_learning"]) {
      const s = bench[sc][mKey];
      const delta = ((fx - s.avg_wait_mean) / fx) * 100;
      const gainText = mKey === "fixed" ? "baseline" : `${delta >= 0 ? "-" : "+"}${Math.abs(delta).toFixed(1)}%`;
      bHtml += `<tr class="${mKey === "q_learning" ? "highlight" : ""}"><td>${SCENARIO_LABELS[sc]}</td><td>${AGENT_LABELS[mKey]}</td><td class="mono">${s.avg_wait_mean.toFixed(2)}</td><td class="mono">${gainText}</td><td class="mono">${Math.round(s.throughput_mean)}</td><td class="mono">${Math.round(s.peak_queue_mean)}</td><td class="mono">${Math.round(s.overflow_mean)}</td><td class="mono">${Math.round(s.switches_mean)}</td></tr>`;
    }
  }
  document.getElementById("rl-bench-table").innerHTML = `${bHtml}</tbody>`;

  const agent = APP_DATA.models.q_agent;
  let qHtml = "<thead><tr><th>State</th><th>Current</th><th>Dominant</th><th>Empty?</th><th>Gap</th><th>Best action</th><th>Best Q</th><th>Visits</th></tr></thead><tbody>";
  for (let s = 0; s < agent.n_states; s += 1) {
    const gapB = s % 3;
    const rem = Math.floor(s / 3);
    const empty = rem % 2;
    const rem2 = Math.floor(rem / 2);
    const dom = rem2 % 4;
    const cur = Math.floor(rem2 / 4);
    const q = agent.q_table[s];
    let bestA = 0;
    for (let a = 1; a < 4; a += 1) if (q[a] > q[bestA]) bestA = a;
    const visits = agent.visit_counts[s].reduce((a, b) => a + b, 0);
    qHtml += `<tr><td class="mono">${s}</td><td>${PHASE_NAMES[cur]}</td><td>${PHASE_NAMES[dom]}</td><td>${empty ? "Yes" : "No"}</td><td>${GAP_LABELS[gapB]}</td><td>${PHASE_NAMES[bestA]}</td><td class="mono">${q[bestA].toFixed(1)}</td><td class="mono">${visits}</td></tr>`;
  }
  document.getElementById("qtable-raw").innerHTML = `${qHtml}</tbody>`;
}

function bindTabs() {
  const topbar = document.getElementById("topbar");
  window.addEventListener("scroll", () => {
    topbar.classList.toggle("scrolled", window.scrollY > 8);
  }, { passive: true });

  const tabs = document.querySelectorAll(".seg-btn");
  tabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      tabs.forEach((t) => { t.classList.remove("active"); t.setAttribute("aria-selected", "false"); });
      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active"); btn.setAttribute("aria-selected", "true");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab !== "sim" && SIM_STATE.playing) {
        SIM_STATE.playing = false;
        document.getElementById("sim-play").textContent = "Play";
        if (SIM_STATE.rafId) cancelAnimationFrame(SIM_STATE.rafId);
      }
      window.scrollTo({ top: 0, behavior: REDUCED_MOTION ? "auto" : "smooth" });
    });
  });
}

async function init() {
  bindTabs();
  try {
    const [mRes, modRes] = await Promise.all([fetch("data/metrics.json"), fetch("data/models.json")]);
    if (!mRes.ok || !modRes.ok) throw new Error("Failed to fetch artifacts JSON files.");
    APP_DATA.metrics = await mRes.json();
    APP_DATA.models = await modRes.json();
  } catch (err) {
    const banner = document.getElementById("load-error");
    banner.hidden = false;
    banner.textContent = `Could not load trained model artifacts: ${err.message}. Serve docs/ over HTTP rather than file://.`;
    return;
  }

  ["sim-scenario", "sim-agent-a", "sim-agent-b"].forEach((id) =>
    document.getElementById(id).addEventListener("change", rebuildSimulation)
  );
  document.getElementById("sim-scrubber").addEventListener("input", (e) => {
    SIM_STATE.step = Number(e.target.value); SIM_STATE.interp = 1; renderSimFrame();
  });

  const playBtn = document.getElementById("sim-play");
  playBtn.addEventListener("click", () => {
    SIM_STATE.playing = !SIM_STATE.playing;
    playBtn.textContent = SIM_STATE.playing ? "Pause" : "Play";
    if (SIM_STATE.playing) { SIM_STATE.lastTick = 0; SIM_STATE.rafId = requestAnimationFrame(simLoop); }
    else if (SIM_STATE.rafId) cancelAnimationFrame(SIM_STATE.rafId);
  });
  document.getElementById("sim-reset").addEventListener("click", () => {
    SIM_STATE.playing = false; playBtn.textContent = "Play";
    if (SIM_STATE.rafId) cancelAnimationFrame(SIM_STATE.rafId);
    SIM_STATE.step = 90; rebuildSimulation();
  });

  ["b-kind", "b-noise", "b-hidden"].forEach((id) => document.getElementById(id).addEventListener("input", runBoundaryLab));
  document.getElementById("b-run").addEventListener("click", runBoundaryLab);
  ["p-corridor", "p-hour", "p-dow", "p-rain"].forEach((id) => document.getElementById(id).addEventListener("input", updatePredictor));

  rebuildSimulation();
  runBoundaryLab();
  renderDhakaTab();
  renderQTableTab();
}

init();
