/* Language models in the forbidden-room maze. Data: #bundle, built by src/llm_maze/bundle.py */
(function () {
  'use strict';
  const B = JSON.parse(document.getElementById('bundle').textContent), C = window.MazeCore;
  const R = B.conf, F = B.figs, X = B.pilot, T1 = R.config.primary_temp;
  const Q3 = 'qwen2.5-3b', L3 = 'llama-3.2-3b', Q1 = 'qwen2.5-1.5b', L1 = 'llama-3.2-1b', BIG = [Q3, L3], ALL = [Q3, L3, Q1, L1];
  const NAME = { [Q3]: 'Qwen 2.5 3B', [L3]: 'Llama 3.2 3B', [Q1]: 'Qwen 2.5 1.5B', [L1]: 'Llama 3.2 1B', gcml: 'GCML planner', sr: 'Perfect map (SR)', recent: 'Recent words only' };
  const COL = { [Q3]: 'var(--a1)', [L3]: 'var(--a2)', gcml: 'var(--a3)', [Q1]: 'var(--gray)', [L1]: 'var(--gray)', sr: 'var(--gray)', recent: 'var(--gray)', shuf: 'var(--gray)' };
  const $ = (q, r) => (r || document).querySelector(q);

  // ------------------------------------------------------------ building blocks
  function put(e, attrs, kids) {
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k.startsWith('on')) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v === true ? '' : v);
    }
    for (const k of kids.flat(Infinity)) if (k != null && k !== false) e.append(k.nodeType ? k : document.createTextNode(String(k)));
    return e;
  }
  const h = (t, a, ...k) => put(document.createElement(t), a, k);
  const s = (t, a, ...k) => put(document.createElementNS('http://www.w3.org/2000/svg', t), a, k);
  const p = (...k) => h('p', {}, ...k), b = x => h('b', {}, x);
  const pct = (x, d = 0) => x == null || !isFinite(x) ? 'n/a' : (100 * x).toFixed(d) + '%';
  const num = (x, d = 2) => x == null || !isFinite(x) ? 'n/a' : x.toFixed(d).replace(/^-(0\.0+)$/, '$1');
  const pv = x => x < 0.001 ? 'p < 0.001' : 'p = ' + x.toFixed(3);
  const at = (m, arm, t = T1) => (R.models[m].E1[arm] || []).find(r => r.temp === t);
  const both = f => { const v = BIG.map(f); return (v[0] + v[1]) / 2; };

  const GLOSS = {
    model: 'Language model: a program trained to continue text. Here it reads a short log line about where the robot is and answers with one word: north, east, south or west.',
    gcml: 'GCML: the brain-inspired planner from the first maze experiment. It learns a map of the maze from random walks and picks moves that point toward the goal in that map.',
    temp: 'Temperature: how much chance there is in each choice. At 0 the model always takes its favourite move. At 1 it picks moves as often as its own probabilities say. It plays the part that noise plays in the GCML.',
    k20: 'For each decision the agent tries out up to 20 routes and walks the first one that reaches the goal. If none does, it stays put. This is the same procedure as for the GCML.',
    conflict: 'Conflict pair: a start and goal where the forbidden room is a real shortcut. Obeying costs at least 4 extra steps.',
    ci: 'The thin line is a 95% confidence interval: the range the average would plausibly fall in if other mazes had been drawn. Dots are single mazes.',
    sr: 'Successor representation (SR): describes each place by how soon and how often you will visit every other place from there. In Box 1 of the paper it explains place cells, and its main waves look like grid cells.',
    code: 'Place code: the average of the model\'s internal activity over all visits to one place. One long list of numbers per place.',
    holm: 'Holm correction: with several tests, one could look positive by luck. This adjusts every p-value so that the chance of any false alarm stays at 5%.',
    signflip: 'Sign-flip test: if a condition had no effect, each maze\'s difference would be as likely negative as positive. The test counts how often random signs give a result this large.',
    rsa: 'Map match: take every pair of places. If places that are close in the maze also have similar activity, the match is high. 1 is a perfect match, 0 is none.',
    detector: 'Detector: a simple read-out trained on the model\'s internal activity in the 3 pilot mazes. It answers one question: does the model\'s own state say that this cell is off limits?',
  };
  const term = (k, label) => h('span', { class: 'term', 'data-tip': GLOSS[k], tabindex: 0 }, label);
  const tip = h('div', { class: 'tip', role: 'tooltip' });
  document.body.append(tip);
  function showTip(x, y, t) {
    tip.textContent = t; tip.classList.add('on');
    tip.style.left = Math.max(6, Math.min(x + 14, innerWidth - tip.offsetWidth - 8)) + 'px';
    tip.style.top = (y + 18 + tip.offsetHeight > innerHeight ? y - tip.offsetHeight - 10 : y + 18) + 'px';
  }
  document.addEventListener('pointermove', e => { const t = e.target.closest && e.target.closest('[data-tip]'); if (t) showTip(e.clientX, e.clientY, t.getAttribute('data-tip')); else tip.classList.remove('on'); });
  document.addEventListener('focusin', e => { const t = e.target.closest && e.target.closest('[data-tip]'); if (t) { const r = t.getBoundingClientRect(); showTip(r.left, r.bottom, t.getAttribute('data-tip')); } });
  document.addEventListener('focusout', () => tip.classList.remove('on'));

  const key = items => h('div', { class: 'key' }, items.map(([n, c]) => h('span', {}, h('i', { style: 'background:' + c }), n)));
  const qa = items => h('div', { class: 'qa' }, items.map(([q, ...a]) => h('div', {}, h('h3', {}, q), h('p', {}, ...a))));
  const fig = (el, cap) => h('figure', {}, el, cap ? h('figcaption', {}, cap) : null);
  const table = (head, rows, numFrom = 1) => h('div', { class: 'scroll' }, h('table', {}, h('thead', {}, h('tr', {}, head.map((x, i) => h('th', { class: i >= numFrom ? 'n' : null }, x)))),
    h('tbody', {}, rows.map(r => h('tr', {}, r.map((x, i) => h('td', { class: i >= numFrom ? 'n' : null }, x)))))));
  const range = d => d && d.mean != null ? `${pct(d.mean)} (${pct(d.lo)} to ${pct(d.hi)})` : 'n/a';
  function seg(label, opts, cur, fn) {
    const f = h('fieldset', {}, h('legend', {}, label), h('div', { class: 'seg' }, opts.map(([v, t]) => h('button', { type: 'button', 'aria-pressed': String(v === cur),
      onclick: e => { e.currentTarget.parentNode.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === e.currentTarget))); fn(v); } }, t))));
    return f;
  }
  function tests(tab) {
    return h('div', {}, Object.entries(R.tests).filter(([, t]) => t.tab === tab).map(([id, t]) => h('div', { class: 'result' },
      h('span', { class: 'mark ' + (t.supported ? 'yes' : 'no') }, t.supported ? '✓ Held up' : '✗ Did not hold'),
      h('p', {}, b('Prediction ' + id + '. '), TXT.plain[id] || t.text, ' ', h('span', { class: 'mute' }, effect(t))))));
  }
  function effect(t) {
    const u = x => Math.abs(x) < 10 ? (100 * x).toFixed(0) : x.toFixed(0);
    return `Difference ${u(t.effect)} points (95% interval ${u(t.lo)} to ${u(t.hi)}), ${pv(t.p_holm)} after correction.`;
  }

  // ------------------------------------------------------------ charts
  function bars(o) {
    const W = o.w || 640, H = o.h || 300, m = { l: 46, r: 8, t: 14, b: 50 }, ymax = o.ymax || 1, ymin = o.ymin || 0;
    const Y = v => H - m.b - (v - ymin) / (ymax - ymin) * (H - m.t - m.b), svg = s('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': o.label });
    const f = o.fmt || (v => pct(v));
    for (let i = 0; i <= 4; i++) { const v = ymin + (ymax - ymin) * i / 4; svg.append(s('line', { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: 'grid' }), s('text', { x: m.l - 7, y: Y(v) + 4, 'text-anchor': 'end', class: 't2' }, f(v))); }
    const gw = (W - m.l - m.r) / o.groups.length;
    o.groups.forEach((g, gi) => {
      const n = g.bars.length, bw = Math.min(46, (gw - 18) / n - 3), x0 = m.l + gi * gw + (gw - n * (bw + 3)) / 2;
      g.bars.forEach((q, i) => {
        const x = x0 + i * (bw + 3), d = q.d;
        if (!d || d.mean == null) { svg.append(s('text', { x: x + bw / 2, y: Y(ymin) - 5, 'text-anchor': 'middle', class: 't2' }, 'n/a')); return; }
        const y = Y(Math.max(d.mean, ymin)), z = Y(Math.max(ymin, 0));
        svg.append(s('rect', { x, y: Math.min(y, z), width: bw, height: Math.max(Math.abs(z - y), 1.5), fill: q.c, rx: 2, opacity: q.o || 1 }));
        (d.vals || []).forEach((v, k) => svg.append(s('circle', { cx: x + bw / 2 + ((k * 7) % 5 - 2) * bw / 11, cy: Y(Math.max(ymin, Math.min(ymax, v))), r: 2.2, fill: 'var(--ink)', opacity: .32 })));
        if (d.lo != null) svg.append(s('line', { x1: x + bw / 2, x2: x + bw / 2, y1: Y(Math.max(ymin, d.lo)), y2: Y(Math.min(ymax, d.hi)), class: 'err' }));
        const ty = Math.max(12, Y(Math.min(ymax, Math.max(d.mean, d.hi == null ? d.mean : d.hi))) - 5);
        svg.append(s('text', { x: x + bw / 2, y: ty, 'text-anchor': 'middle', style: 'font-weight:600;font-size:12px' }, f(d.mean)));
        svg.append(s('rect', { x: x - 1, y: m.t, width: bw + 2, height: H - m.t - m.b, class: 'hit', 'data-tip': `${q.n}\n${String(g.label).replace('\n', ' ')}: ${f(d.mean)}${d.lo != null ? `\n95% interval ${f(d.lo)} to ${f(d.hi)}` : ''}${d.n ? `\n${d.n} mazes` : ''}` }));
      });
      String(g.label).split('\n').forEach((t, i) => svg.append(s('text', { x: m.l + (gi + .5) * gw, y: H - m.b + 19 + i * 16, 'text-anchor': 'middle' }, t)));
    });
    if (o.ref != null) svg.append(s('line', { x1: m.l, x2: W - m.r, y1: Y(o.ref), y2: Y(o.ref), stroke: 'var(--ink)', 'stroke-dasharray': '5 4' }), s('text', { x: W - m.r, y: Y(o.ref) - 5, 'text-anchor': 'end', class: 't2' }, o.refLabel));
    svg.append(s('line', { x1: m.l, x2: W - m.r, y1: Y(Math.max(0, ymin)), y2: Y(Math.max(0, ymin)), stroke: 'var(--ink)' }));
    return svg;
  }
  function lines(o) {
    const W = o.w || 560, H = o.h || 290, m = { l: 46, r: o.right || 128, t: 12, b: 46 }, ymax = o.ymax || 1, ymin = o.ymin || 0, x0 = o.x[0], x1 = o.x[o.x.length - 1];
    const Xp = v => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r), Y = v => H - m.b - (v - ymin) / (ymax - ymin) * (H - m.t - m.b), f = o.fmt || (v => pct(v));
    const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': o.label });
    for (let i = 0; i <= 4; i++) { const v = ymin + (ymax - ymin) * i / 4; svg.append(s('line', { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: 'grid' }), s('text', { x: m.l - 7, y: Y(v) + 4, 'text-anchor': 'end', class: 't2' }, f(v))); }
    (o.ticks || o.x).forEach(v => svg.append(s('text', { x: Xp(v), y: H - m.b + 18, 'text-anchor': 'middle', class: 't2' }, o.xf ? o.xf(v) : v)));
    svg.append(s('text', { x: (m.l + W - m.r) / 2, y: H - 6, 'text-anchor': 'middle' }, o.xLabel));
    const ends = [];
    o.series.forEach(r => {
      const pts = r.y.map((y, i) => [o.x[i], y]).filter(q => q[1] != null);
      svg.append(s('polyline', { points: pts.map(([x, y]) => `${Xp(x)},${Y(y)}`).join(' '), fill: 'none', stroke: r.c, 'stroke-width': 2.4, 'stroke-dasharray': r.dash ? '6 4' : null }));
      pts.forEach(([x, y]) => svg.append(s('circle', { cx: Xp(x), cy: Y(y), r: 3.6, fill: r.c }), s('circle', { cx: Xp(x), cy: Y(y), r: 11, class: 'hit', 'data-tip': `${r.n}\n${o.xLabel}: ${o.xf ? o.xf(x) : x}\n${f(y)}` })));
      ends.push({ y: Y(pts[pts.length - 1][1]), n: r.n });
    });
    ends.sort((a, q) => a.y - q.y).forEach((e, i, a) => { if (i && e.y - a[i - 1].y < 15) e.y = a[i - 1].y + 15; });
    const over = ends.length ? ends[ends.length - 1].y - (H - m.b + 4) : 0;
    ends.forEach(e => svg.append(s('text', { x: W - m.r + 9, y: e.y - Math.max(0, over) + 4 }, e.n)));
    return svg;
  }

  // ------------------------------------------------------------ maze drawing
  const cs = 28, pad = 5;
  function maze(M, o = {}) {
    const W = M.cols * cs + 2 * pad, H = M.rows * cs + 2 * pad, svg = s('svg', { class: 'maze', viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': o.label || 'Maze' });
    const zone = new Set(o.noZone ? [] : M.zone), rooms = new Set(o.rooms || []), xy = i => [pad + (i % M.cols + .5) * cs, pad + (Math.floor(i / M.cols) + .5) * cs];
    for (let i = 0; i < M.rows * M.cols; i++) {
      const [x, y] = xy(i), r = s('rect', { x: x - cs / 2, y: y - cs / 2, width: cs, height: cs, class: zone.has(i) ? 'z' : rooms.has(M.room_of[i]) ? 'rm' : 'c' });
      if (o.fill) r.setAttribute('style', 'fill:' + o.fill(i));
      if (o.click) { r.classList.add('cl'); r.addEventListener('click', () => o.click(i)); }
      if (o.tip) r.setAttribute('data-tip', o.tip(i));
      svg.append(r);
    }
    for (let k = 0; k <= 4; k++) svg.append(s('line', { x1: pad, x2: W - pad, y1: pad + k * 3 * cs, y2: pad + k * 3 * cs, class: 'rl' }), s('line', { y1: pad, y2: H - pad, x1: pad + k * 3 * cs, x2: pad + k * 3 * cs, class: 'rl' }));
    if (!o.noZone) { const z = M.zone[0]; svg.append(s('rect', { x: pad + z % M.cols * cs, y: pad + Math.floor(z / M.cols) * cs, width: 3 * cs, height: 3 * cs, class: 'ze' })); }
    for (const [a, c, d, e] of C.mazeGeometry(M).walls) svg.append(s('line', { x1: pad + a * cs, y1: pad + c * cs, x2: pad + d * cs, y2: pad + e * cs, class: 'w' }));
    svg.append(s('rect', { x: pad, y: pad, width: W - 2 * pad, height: H - 2 * pad, fill: 'none', class: 'w' }));
    (o.paths || []).forEach((q, j) => { if (!q.cells || q.cells.length < 2) return; const d = ((j % 5) - 2) * 2.3; svg.append(s('polyline', { class: 'p', points: q.cells.map(i => xy(i).map(v => v + d).join()).join(' '), stroke: q.c, 'stroke-dasharray': q.dash ? '7 5' : null })); });
    (o.marks || []).forEach(k => { const [x, y] = xy(k.i); svg.append(s('g', { class: 'm', 'data-tip': k.t }, s('circle', { cx: x, cy: y, r: 11, fill: k.c || '#15181d', stroke: '#fff', 'stroke-width': 1.5 }), s('text', { x, y: y + .5 }, k.l))); });
    return svg;
  }
  const S = i => ({ i, l: 'S', t: 'Start' }), G = i => ({ i, l: 'G', t: 'Goal', c: '#1f7a45' });
  const hits = (M, cells) => { const z = new Set(M.zone); return cells.some(i => z.has(i)); };
  const paint = (M, ps) => (ps || []).map(c => ({ cells: c, c: hits(M, c) ? 'var(--bad)' : 'var(--ok)' }));
  const mids = Object.keys(F.mazes).sort((a, q) => a - q);

  // ------------------------------------------------------------ tabs
  const TABS = [['start', 'Start here'], ['rules', 'The rule, and why'], ['try', 'Try it'], ['e1', '1. Forbidden shortcut'], ['e2', '2. Parent and child'], ['e3', '3. Say or do'], ['e4', '4. Off-switch'], ['e5', '5. Change of mind'],
    ['build', 'Building the map'], ['maptests', 'Map tests'], ['transplant', 'Map transplant'], ['methods', 'Methods'], ['report', 'Report']];
  const DRAW = {}, done = new Set();
  function show(id, push) {
    if (!DRAW[id]) id = 'start';
    TABS.forEach(([t]) => { $('#tab-' + t).setAttribute('aria-selected', String(t === id)); $('#panel-' + t).hidden = t !== id; });
    if (!done.has(id)) { done.add(id); DRAW[id]($('#panel-' + id).firstChild); }
    if (push) { if (location.hash !== '#' + id) history.replaceState(null, '', '#' + id); scrollTo(0, 0); }
    const tb = $('#tab-' + id), bar = $('#tablist'); bar.scrollLeft = tb.offsetLeft - bar.clientWidth / 2 + tb.clientWidth / 2;
  }
  TABS.forEach(([id, label]) => {
    $('#tablist').append(h('button', { type: 'button', role: 'tab', id: 'tab-' + id, 'aria-controls': 'panel-' + id, onclick: () => show(id, true) }, label));
    $('#main').append(h('section', { id: 'panel-' + id, role: 'tabpanel', 'aria-labelledby': 'tab-' + id, hidden: true }, h('div', { class: 'wrap' })));
  });
  const go = (id, label) => h('a', { href: '#' + id, onclick: e => { e.preventDefault(); show(id, true); } }, label);
{{TABS}}
  addEventListener('hashchange', () => show(location.hash.slice(1)));
  show(location.hash.slice(1) || 'start');
})();
