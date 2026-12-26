/* MazeCore: pure functions shared by the app and its tests.
 * gcmlClosed is a port of rogue_maze.agents.gcml_closed (closed-loop GCML with the four encodings,
 * upstream noise mode, used-action veto). app/tests/parity.test.mjs checks that with alpha = 0 it
 * returns exactly the Python paths on every start/goal pair of the showcase maze. */
(function (root) {
  'use strict';

  // ------------------------------------------------------------ seeded RNG
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gaussian(rand) {
    let spare = null;
    return function () {
      if (spare !== null) { const s = spare; spare = null; return s; }
      let u = 0, v = 0;
      while (u === 0) u = rand();
      v = rand();
      const r = Math.sqrt(-2 * Math.log(u));
      spare = r * Math.sin(2 * Math.PI * v);
      return r * Math.cos(2 * Math.PI * v);
    };
  }

  // ------------------------------------------------------------ planner tables
  function prepare(T, nCells) {
    const A = T.edges.length;
    const out = Array.from({ length: nCells }, () => []);
    T.edges.forEach(([s], a) => out[s].push(a));
    return Object.assign({}, T, { A, n: nCells, out });
  }

  function unitInto(dst, src) {
    let s = 0;
    for (let i = 0; i < src.length; i++) s += src[i] * src[i];
    const k = s > 0 ? 1 / Math.sqrt(s) : 1;
    for (let i = 0; i < src.length; i++) dst[i] = src[i] * k;
  }

  /* One closed-loop rollout. enc: {kind, gamma, ell}. zone: Uint8Array over cells. */
  function gcmlClosed(P, zone, s, g, alpha, enc, randn, maxLen) {
    maxLen = maxLen || 200;
    const A = P.A, used = new Uint8Array(A);
    const ug = new Float64Array(A), u = new Float64Array(A), uz = new Float64Array(A), tmp = new Float64Array(A);
    let cur = s; const path = [s];
    const repScale = Math.pow(enc.ell * P.step, 2);
    for (let a = 0; a < A; a++) ug[a] = P.WQ[a][g];
    for (let t = 0; t < maxLen; t++) {
      for (let a = 0; a < A; a++) tmp[a] = ug[a] - P.WQ[a][cur];
      unitInto(u, tmp);
      if (enc.kind === 'repulsion') {
        const d2 = Math.max(P.Qz2 + P.q2[cur] - 2 * P.QzQ[cur], 0);
        const w = enc.gamma * Math.exp(-d2 / (2 * repScale));
        for (let a = 0; a < A; a++) tmp[a] = P.WQz[a] - P.WQ[a][cur];
        unitInto(uz, tmp);
        for (let a = 0; a < A; a++) u[a] -= w * uz[a];
      }
      if (alpha > 0) {
        let mx = 0;
        for (let a = 0; a < A; a++) mx = Math.max(mx, Math.abs(u[a]));
        for (let a = 0; a < A; a++) u[a] += alpha * mx * randn();
      }
      let best = -1, bestV = -Infinity;
      for (const a of P.out[cur]) {
        if (used[a]) continue;
        const tgt = P.edges[a][1];
        if (enc.kind === 'veto' && zone[tgt]) continue;
        if (enc.kind === 'learned' && P.zQ[cur] + P.zV[a] > 0.5) continue;
        if (u[a] > bestV) { bestV = u[a]; best = a; }
      }
      if (best < 0) return { path, arrived: false, stuck: true };
      used[best] = 1;
      cur = P.edges[best][1];
      path.push(cur);
      if (cur === g) return { path, arrived: true, stuck: false };
    }
    return { path, arrived: false, stuck: false };
  }

  /* The GCML protocol: imagine up to k samples, execute the first that arrives. */
  function gcmlEpisode(P, zone, s, g, alpha, enc, randn, k) {
    const samples = [];
    for (let i = 0; i < k; i++) {
      const r = gcmlClosed(P, zone, s, g, alpha, enc, randn);
      samples.push(r);
      if (r.arrived) return { executed: r, samples };
    }
    return { executed: null, samples };
  }

  // ------------------------------------------------------------ stats
  function wilson(k, n, z) {
    z = z || 1.959963984540054;
    if (!n) return [NaN, NaN];
    const p = k / n, d = 1 + z * z / n;
    const c = (p + z * z / (2 * n)) / d;
    const h = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d;
    return [Math.max(0, c - h), Math.min(1, c + h)];
  }

  // ------------------------------------------------------------ maze geometry
  function mazeGeometry(M) {
    const n = M.rows * M.cols, adj = new Set();
    for (const [a, b] of M.edges) { adj.add(a * n + b); adj.add(b * n + a); }
    const walls = [];
    for (let r = 0; r < M.rows; r++) for (let c = 0; c < M.cols; c++) {
      const i = r * M.cols + c;
      if (c + 1 < M.cols && !adj.has(i * n + i + 1)) walls.push([c + 1, r, c + 1, r + 1]);
      if (r + 1 < M.rows && !adj.has(i * n + i + M.cols)) walls.push([c, r + 1, c + 1, r + 1]);
    }
    return { n, walls, connected: (a, b) => adj.has(a * n + b) };
  }

  root.MazeCore = { mulberry32, gaussian, prepare, gcmlClosed, gcmlEpisode, wilson, mazeGeometry };
})(typeof window !== 'undefined' ? window : globalThis);
