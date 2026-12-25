'use strict';
// Plots for the Solver page: the solver sends the points, this draws them as SVG.
// Lines of 2px in the categorical colours --s1..--s4 (set for light and dark in app.css), a legend for two or more
// lines, a crosshair with a tooltip that lists every line at the pointer (also with the arrow keys), and a table view.
const GRPlot = (() => {
  const W = 720, H = 400, M = { l: 58, r: 18, t: 14, b: 34 }, store = new Map();
  let next = 0;
  const num = v => v === null || v === undefined || !isFinite(v) ? '—' : Math.abs(v) >= 1e5 || (Math.abs(v) < 1e-4 && v !== 0) ? power(v) : String(+v.toPrecision(6));
  const power = v => { const [m, e] = v.toExponential(3).split('e'); return `${+m}·10${[...String(+e)].map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[c] || '⁻').join('')}` };
  function ticks(lo, hi, n = 6) {
    const raw = (hi - lo) / n, p = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].map(k => k * p).find(s => s >= raw);
    const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
    return out;
  }
  // a region of the plane: the shaded area, its boundary lines (dashed where they do not belong), and the stretch of y at the pointer
  const span1 = (r, v) => r.length ? r.map(([a, b]) => a === null && b === null ? `any ${v} shown` : a === null ? `${v} < ${num(b)}` : b === null ? `${v} > ${num(a)}` : `${num(a)} < ${v} < ${num(b)}`).join(' or ') : 'outside the region';
  function region(P, tex, E) {
    const id = 'p' + (++next), many = P.series.length > 4, col = i => many ? 'var(--mute)' : `var(--s${i + 1})`;
    store.set(id, P);
    const { X, Y, frame, clip } = base(P, id), xy = r => r.map(([x, y]) => X(x).toFixed(1) + ' ' + Y(y).toFixed(1)).join('L');
    const key = (s, i) => `<svg class="key" width="22" height="4" aria-hidden="true"><line x1="1" x2="21" y1="2" y2="2" style="stroke:${col(i)}"${s.strict ? ' stroke-dasharray="5 4"' : ''}/></svg>`;
    const legend = many ? '' : `<div class="plg">${P.series.map((s, i) => `<span>${key(s, i)}${tex(s.label)}</span>`).join('')}</div>`;
    const v = plainName(P.up), rows = Array.from({ length: 11 }, (_, k) => P.cols[Math.round(k * (P.cols.length - 1) / 10)]);
    return `<figure class="plt" data-plot="${id}">${legend}<div class="pbox"><svg viewBox="0 0 ${W} ${H}" tabindex="0" role="img" aria-label="${E('Shaded region where ' + P.series.map(s => s.plain).join(' and ') + '. The stretches inside are in the table below.')}">
      ${clip}<g class="ax">${frame}</g><g clip-path="url(#${id}c)"><path class="area" d="${P.shade.map(o => 'M' + xy(o) + 'Z').join('')}"/>${P.series.map((s, i) => `<path class="ln open" style="stroke:${col(i)}" d="${s.runs.map(r => 'M' + xy(r)).join('')}"/><path class="ln" style="stroke:${col(i)}" d="${s.solid.map(r => 'M' + xy(r)).join('')}"/>`).join('')}${P.corners.map(([x, y]) => `<circle class="dot" r="4" cx="${X(x)}" cy="${Y(y)}" style="fill:var(--ink)"/>`).join('')}<line class="xh" y1="${M.t}" y2="${H - M.b}" x1="-9" x2="-9"/></g></svg>
      <div class="ptip" hidden></div></div><details class="pltt"><summary>Values</summary><table class="chk"><thead><tr><th>${tex(P.var)}</th><th>${tex(P.up)} inside the region</th></tr></thead><tbody>${rows.map(([x, r]) => `<tr><td>${num(x)}</td><td>${E(span1(r, v))}</td></tr>`).join('')}</tbody></table></details></figure>`;
  }
  // a map of two variables: contour lines (one hue, stronger = larger), field arrows, a region or a path with its direction, marked points
  const SHAPE = { max: 'M0-7L6.5 5H-6.5Z', min: 'M0 7L6.5-5H-6.5Z', saddle: 'M0-7L7 0L0 7L-7 0Z' }, KIND = { max: 'maximum', min: 'minimum', saddle: 'saddle point' };
  const shape = (k, x, y) => SHAPE[k] ? `<path class="mk-${k}" transform="translate(${x} ${y})" d="${SHAPE[k]}"/>` : `<circle class="mk-eq${/^unstable/.test(k) ? ' un' : ''}" r="5" cx="${x}" cy="${y}"/>${/spiral|centre/.test(k) ? `<circle class="mk-eq un" r="${/^(un)?stable/.test(k) ? 2 : 1.2}" cx="${x}" cy="${y}"/>` : ''}`;
  const tone = t => `color-mix(in oklab,var(--s1) ${Math.round(48 + 52 * t)}%,var(--card))`;
  const arrow = (x, y, dx, dy, len, mid, cls, hw = 3.2) => {       // in pixels; mid: the arrow is centred on its place
    const a = mid ? -.5 : 0, x0 = x + dx * len * a, y0 = y + dy * len * a, x1 = x0 + dx * len, y1 = y0 + dy * len, h = Math.min(len * .55, hw * 2.2), w = h / 2.2, f = v => v.toFixed(1);
    return `<path class="${cls}" d="M${f(x0)} ${f(y0)}L${f(x1 - dx * h * .6)} ${f(y1 - dy * h * .6)}"/><path class="${cls} tip" d="M${f(x1)} ${f(y1)}L${f(x1 - dx * h - dy * w)} ${f(y1 - dy * h + dx * w)}L${f(x1 - dx * h + dy * w)} ${f(y1 - dy * h - dx * w)}Z"/>`;
  };
  const marksSvg = (M, X, Y, used = []) => M.map(m => { const x = X(m.x), y = Y(m.y); used.push([x, y]); const left = x > W - M0.r - 90; return shape(m.k, x, y) + (m.v === null ? '' : `<text class="lab" x="${x + (left ? -11 : 11)}" y="${y + (y < M0.t + 16 ? 16 : -7)}" text-anchor="${left ? 'end' : 'start'}">${num(m.v)}</text>`) }).join('');
  const marksKey = (M, E) => [...new Set(M.map(m => m.k))].map(k => `<span><svg class="key sq" width="16" height="16" viewBox="-8 -8 16 16" aria-hidden="true">${shape(k, 0, 0)}</svg>${KIND[k] || E(k)}</span>`).join('');
  const M0 = M;
  function map(P, tex, E) {
    const id = 'p' + (++next), L = P.labels || {}; store.set(id, P);
    const { X, Y, frame, clip } = base(P, id), px = (W - M.l - M.r) / (P.x[1] - P.x[0]), py = (H - M.t - M.b) / (P.y[1] - P.y[0]);
    const d = r => 'M' + r.map(([x, y]) => X(x).toFixed(1) + ' ' + Y(y).toFixed(1)).join('L');
    const dir = (u, v) => { const a = u * px, b = -v * py, n = Math.hypot(a, b) || 1; return [a / n, b / n] };
    const A = P.arrows && P.arrows.list.length ? P.arrows : null;
    const field = A ? A.list.map(([x, y, u, v]) => { const m = Math.hypot(u, v); if (!m) return ''; const [a, b] = dir(u, v); if (P.slopes) return `<path class="fa" d="M${(X(x) - 9 * a).toFixed(1)} ${(Y(y) - 9 * b).toFixed(1)}L${(X(x) + 9 * a).toFixed(1)} ${(Y(y) + 9 * b).toFixed(1)}"/>`; return arrow(X(x), Y(y), a, b, Math.max(4, 36 * Math.sqrt(Math.min(1, m / A.ref))), true, 'fa') }).join('') : '';
    const used = [], marks = marksSvg(P.marks, X, Y, used);
    let names = '';
    const lines = P.levels.map(l => {
      const r = l.runs.reduce((a, b) => b.length > a.length ? b : a), q = [.5, .3, .7, .15, .85].map(f => r[Math.floor(f * (r.length - 1))]).map(([x, y]) => [X(x), Y(y)]).find(([x, y]) => x > M.l + 18 && x < W - M.r - 18 && y > M.t + 10 && y < H - M.b - 10 && used.every(([a, b]) => Math.abs(a - x) > 46 || Math.abs(b - y) > 20));
      if (q && r.length > 14) { used.push(q); names += `<text class="lab lv" x="${q[0].toFixed(1)}" y="${(q[1] + 4).toFixed(1)}" text-anchor="middle">${num(l.v)}</text>` }
      return `<path class="cl" style="stroke:${tone(l.t)}" d="${l.runs.map(d).join('')}"/>`;
    }).join('');
    const line = P.lines.map(l => `<path class="ln ${l.k ? 'best' : 'cv'}" d="${l.runs.map(d).join('')}"/>`).join(''), path = P.path.map(r => `<path class="ln cv" d="${d(r)}"/>`).join('');
    const edge = P.edge.map(e => `<path class="ln cv${e.strict ? ' open' : ''}" d="${d(e.run)}"/>`).join(''), heads = P.heads.map(([x, y, u, v]) => { const [a, b] = dir(u, v); return L.edge === '\\mathbf{n}' || P.from ? arrow(X(x), Y(y), a, b, P.from ? 60 : 26, false, 'ha', 4.5) : arrow(X(x), Y(y), a, b, 15, true, 'ha', 6.5) }).join('');
    const k = (inner, w = 26) => `<svg class="key" style="width:${w}px;height:12px" viewBox="0 0 ${w} 12" aria-hidden="true">${inner}</svg>`;
    const curve = P.lines.filter(l => l.k), cond = P.lines.some(l => !l.k);
    const legend = [P.levels.length && `<span>${k([0, .5, 1].map((t, i) => `<path class="cl" style="stroke:${tone(t)}" d="M${i * 12 + 1} 6h9"/>`).join(''), 36)}${tex(L.f || 'f')} from ${num(P.levels[0].v)} to ${num(P.levels[P.levels.length - 1].v)}</span>`,
      A && `<span>${k(P.slopes ? '<path class="fa" d="M1 10L24 2"/>' : arrow(1, 6, 1, 0, 24, false, 'fa'))}${tex(L.F)}</span>`, (P.edge.length || P.path.length) && `<span>${k(`<path class="ln cv" d="M1 6h24"/>`)}${L.area ? tex('\\partial D') : P.path.length ? tex(L.path || 'C') : 'edge of the region'}</span>`,
      (L.edge === '\\mathbf{n}' || P.from) && `<span>${k(arrow(1, 6, 1, 0, 24, false, 'ha', 4.5))}${tex(L.edge || L.path)}</span>`, cond && `<span>${k(`<path class="ln cv" d="M1 6h24"/>`)}the condition</span>`,
      ...new Set(curve.map(l => `<span>${k(`<path class="ln best" d="M1 6h24"/>`)}${KIND[l.k] || E(l.k)} ${num(l.v)} all along</span>`)), marksKey(P.marks, E)].filter(Boolean).join('');
    const heads_ = [P.var, P.up, ...(P.grid.f ? [L.f || 'f'] : []), ...(P.slopes ? [] : P.grid.u ? [L.F + '\\text{, across}', L.F + '\\text{, up}'] : []), ...(P.slopes ? [L.F] : [])];
    const mtab = P.marks.length ? `<table class="chk"><thead><tr><th>Point</th><th>${tex(P.var)}</th><th>${tex(P.up)}</th>${P.marks.some(m => m.v !== null) ? `<th>${tex(L.f || 'f')}</th>` : ''}</tr></thead><tbody>${P.marks.map(m => `<tr><td>${KIND[m.k] || E(m.k)}</td><td>${num(m.x)}</td><td>${num(m.y)}</td>${m.v === null ? '' : `<td>${num(m.v)}</td>`}</tr>`).join('')}</tbody></table>` : '';
    const what = [P.levels.length && 'contour lines', A && (P.slopes ? 'short lines with the slope at each place' : 'arrows of a field'), P.edge.length && 'a region', P.path.length && (P.starts ? 'solution curves' : 'a path'), P.marks.length && P.marks.map(m => `a ${KIND[m.k] || m.k} at ${num(m.x)}, ${num(m.y)}`).join(', ')].filter(Boolean).join(', ');
    const hint = [P.levels.length && 'Along a contour line the value stays the same; a stronger colour means a larger value.', A && !P.slopes && `An arrow twice as long stands for a field four times as strong${A.cut ? `; those stronger than ${num(A.ref)} are drawn no longer` : ''}.`, P.slopes && 'Each short line has the slope of the solution that passes there.', P.marks.some(m => m.k === 'centre or spiral') && 'Centre or spiral: the linear part at that point does not settle which.', P.note].filter(Boolean).join(' ');
    return `<figure class="plt" data-plot="${id}"><div class="plg">${legend}</div><div class="pbox"><svg viewBox="0 0 ${W} ${H}" tabindex="0" role="img" aria-label="${E('Picture with ' + what + '. Values are in the table below.')}">
      ${clip}<g class="ax">${frame}</g><g clip-path="url(#${id}c)">${P.shade.length ? `<path class="area cv" d="${P.shade.map(o => d(o) + 'Z').join('')}"/>` : ''}${lines}${field}${edge}${line}${path}${heads}${names}${marks}${(P.starts || []).map(([x, y]) => `<circle class="st" r="4" cx="${X(x)}" cy="${Y(y)}"/>`).join('')}<line class="xh" y1="${M.t}" y2="${H - M.b}" x1="-9" x2="-9"/><line class="xh" x1="${M.l}" x2="${W - M.r}" y1="-9" y2="-9"/></g></svg>
      <div class="ptip" hidden></div></div><p class="hint">${hint}</p><details class="pltt"><summary>Values</summary>${mtab}<table class="chk"><thead><tr>${heads_.map(h => `<th>${tex(h)}</th>`).join('')}</tr></thead><tbody>${P.table.map(r => `<tr>${(P.slopes ? [r[0], r[1], r[3]] : r).map(v => `<td>${num(v)}</td>`).join('')}</tr>`).join('')}</tbody></table></details></figure>`;
  }
  // the value between four places of the grid
  function between(P, g, x, y) {
    const i = (x - P.x[0]) / (P.x[1] - P.x[0]) * P.grid.nx, j = (y - P.y[0]) / (P.y[1] - P.y[0]) * P.grid.ny, a = Math.min(P.grid.nx - 1, Math.floor(i)), b = Math.min(P.grid.ny - 1, Math.floor(j)), s = i - a, t = j - b;
    const q = [g[b][a], g[b][a + 1], g[b + 1][a], g[b + 1][a + 1]];
    return q.includes(null) ? null : (q[0] * (1 - s) + q[1] * s) * (1 - t) + (q[2] * (1 - s) + q[3] * s) * t;
  }
  function wireMap(P, svg, tip) {
    const [x0, x1] = P.x, [y0, y1] = P.y, X = x => M.l + (x - x0) / (x1 - x0) * (W - M.l - M.r), Y = y => M.t + (y1 - y) / (y1 - y0) * (H - M.t - M.b), [vx, hx] = svg.querySelectorAll('.xh'), n3 = v => v === null ? '—' : String(+v.toPrecision(3));
    let cur = null;
    const row = t => { const e = document.createElement('div'); e.textContent = t; tip.append(e) };
    const show = (x, y) => {
      cur = [x, y] = [Math.min(x1, Math.max(x0, x)), Math.min(y1, Math.max(y0, y))];
      vx.setAttribute('x1', X(x)); vx.setAttribute('x2', X(x)); hx.setAttribute('y1', Y(y)); hx.setAttribute('y2', Y(y));
      tip.replaceChildren(); row(`(${plainName(P.var)}, ${plainName(P.up)}) = (${n3(x)}, ${n3(y)})`); tip.firstChild.className = 'th';
      const m = P.marks.find(m => Math.hypot(X(m.x) - X(x), Y(m.y) - Y(y)) < 12), G = P.grid;
      if (m) row(`${KIND[m.k] || m.k}${m.v === null ? '' : ' ' + num(m.v)} at (${num(m.x)}, ${num(m.y)})`);
      else if (G.f) row(`value ≈ ${n3(between(P, G.f, x, y))}`);
      if (P.slopes) row(`slope ≈ ${n3(between(P, G.v, x, y))}`);
      else if (G.u) { const u = between(P, G.u, x, y), v = between(P, G.v, x, y); row(`arrow ≈ (${n3(u)}, ${n3(v)})`); if (u !== null && v !== null) row(`length ≈ ${n3(Math.hypot(u, v))}`) }
      tip.hidden = false;
      const box = svg.getBoundingClientRect(), p = X(x) / W * box.width, q = Y(y) / H * box.height;
      tip.style.left = Math.max(4, p + 14 + tip.offsetWidth > box.width ? p - 14 - tip.offsetWidth : p + 14) + 'px';
      tip.style.top = Math.max(4, q + 14 + tip.offsetHeight > box.height ? q - 14 - tip.offsetHeight : q + 14) + 'px';
    };
    const hide = () => { tip.hidden = true; vx.setAttribute('x1', -9); vx.setAttribute('x2', -9); hx.setAttribute('y1', -9); hx.setAttribute('y2', -9) };
    svg.addEventListener('pointermove', e => {
      const b = svg.getBoundingClientRect(), u = (e.clientX - b.left) / b.width * W, v = (e.clientY - b.top) / b.height * H;
      if (u < M.l || u > W - M.r || v < M.t || v > H - M.b) return hide();
      show(x0 + (u - M.l) / (W - M.l - M.r) * (x1 - x0), y1 - (v - M.t) / (H - M.t - M.b) * (y1 - y0));
    });
    svg.addEventListener('pointerleave', hide); svg.addEventListener('blur', hide);
    svg.addEventListener('keydown', e => {
      const s = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key]; if (!s) return;
      e.preventDefault(); const [x, y] = cur || [(x0 + x1) / 2, (y0 + y1) / 2]; show(x + s[0] * (x1 - x0) / 60, y + s[1] * (y1 - y0) / 40);
    });
    svg.addEventListener('focus', () => show(...(cur || [(x0 + x1) / 2, (y0 + y1) / 2])));
  }
  const plainName = t => t.replace(/\\/g, '');
  function base(P, id) {
    const [x0, x1] = P.x, [y0, y1] = P.y;
    const X = x => M.l + (x - x0) / (x1 - x0) * (W - M.l - M.r), Y = y => M.t + (y1 - y) / (y1 - y0) * (H - M.t - M.b);
    const grid = ticks(x0, x1).map(v => `<line x1="${X(v)}" x2="${X(v)}" y1="${M.t}" y2="${H - M.b}" class="g"/><text x="${X(v)}" y="${H - M.b + 20}" text-anchor="middle">${num(v)}</text>`).join('') +
      ticks(y0, y1).map(v => `<line x1="${M.l}" x2="${W - M.r}" y1="${Y(v)}" y2="${Y(v)}" class="g"/><text x="${M.l - 8}" y="${Y(v) + 4}" text-anchor="end">${num(v)}</text>`).join('');
    const zero = (x0 < 0 && x1 > 0 ? `<line x1="${X(0)}" x2="${X(0)}" y1="${M.t}" y2="${H - M.b}" class="z"/>` : '') + (y0 < 0 && y1 > 0 ? `<line x1="${M.l}" x2="${W - M.r}" y1="${Y(0)}" y2="${Y(0)}" class="z"/>` : '');
    const clip = `<defs><clipPath id="${id}c"><rect x="${M.l}" y="${M.t}" width="${W - M.l - M.r}" height="${H - M.t - M.b}"/></clipPath></defs>`;
    return { X, Y, frame: grid + zero, clip };
  }
  function html(P, tex, E) {
    if (P.kind === 'region') return region(P, tex, E);
    if (P.kind === 'map') return map(P, tex, E);
    const id = 'p' + (++next), [x0, x1] = P.x;
    store.set(id, P);
    const { X, Y, frame, clip } = base(P, id);
    const lines = P.series.map((s, i) => `<path class="ln" style="stroke:var(--s${i + 1})" d="${s.runs.map(r => 'M' + r.map(([x, y]) => X(x).toFixed(1) + ' ' + Y(y).toFixed(1)).join('L')).join('')}"/>`).join('');
    const key = i => `<svg class="key" width="18" height="4" aria-hidden="true"><line x1="0" x2="18" y1="2" y2="2" style="stroke:var(--s${i + 1})"/></svg>`;
    const pts = P.marks || [], legend = P.series.length > 1 || pts.length ? `<div class="plg">${P.series.length > 1 ? P.series.map((s, i) => `<span>${key(i)}${tex(s.label)}</span>`).join('') : ''}${marksKey(pts, E)}</div>` : '';
    const table = `<details class="pltt"${P.open ? ' open' : ''}><summary>Values</summary><table class="chk"><thead><tr><th>${tex(P.var)}</th>${P.series.map(s => `<th>${tex(s.label)}</th>`).join('')}</tr></thead><tbody>${P.table.map(r => `<tr>${r.map(v => `<td>${num(v)}</td>`).join('')}</tr>`).join('')}</tbody></table></details>`;
    const name = P.series.map(s => s.plain).join(', ');
    return `<figure class="plt" data-plot="${id}">${legend}<div class="pbox"><svg viewBox="0 0 ${W} ${H}" tabindex="0" role="img" aria-label="${E('Plot of ' + name + ' for ' + P.var + ' from ' + num(x0) + ' to ' + num(x1) + '. Values are in the table below.')}">
      ${clip}<g class="ax">${frame}</g><g clip-path="url(#${id}c)">${lines}<line class="xh" y1="${M.t}" y2="${H - M.b}" x1="-9" x2="-9"/>${P.series.map((s, i) => `<circle class="dot" r="4" cx="-9" cy="-9" style="fill:var(--s${i + 1})"/>`).join('')}${marksSvg(pts, X, Y)}</g></svg>
      <div class="ptip" hidden></div></div>${table}</figure>`;
  }
  // the value of one line at x: the nearest point, if it is close enough
  function at(s, x, span) {
    let best = null, d = Infinity;
    for (const r of s.runs) {
      if (x < r[0][0] - span * .01 || x > r[r.length - 1][0] + span * .01) continue;
      let lo = 0, hi = r.length - 1;
      while (hi - lo > 1) { const m = (lo + hi) >> 1; if (r[m][0] < x) lo = m; else hi = m }
      for (const q of [r[lo], r[hi]]) if (Math.abs(q[0] - x) < d) { d = Math.abs(q[0] - x); best = q }
    }
    return best && d < span * .01 ? best : null;
  }
  // Saving: a copy of the drawing that stands alone, with the colours it has on the page and its legend as text above it
  const rgb = c => { const k = document.createElement('canvas'); k.width = k.height = 1; const g = k.getContext('2d', { willReadFrequently: true }); g.fillStyle = c; g.fillRect(0, 0, 1, 1); const [r, b, u, a] = g.getImageData(0, 0, 1, 1).data; return [`rgb(${r},${b},${u})`, +(a / 255).toFixed(3)] };
  const LOOK = ['stroke-width', 'stroke-dasharray', 'stroke-linecap', 'stroke-linejoin', 'font-size', 'font-weight', 'text-anchor', 'dominant-baseline', 'paint-order', 'opacity'];
  function plainly(from, to) {
    const s = getComputedStyle(from);
    for (const k of ['fill', 'stroke']) if (s[k] === 'none') to.setAttribute(k, 'none'); else { const [c, a] = rgb(s[k]), o = a * parseFloat(s[k + 'Opacity'] || 1); to.setAttribute(k, c); if (o < 1) to.setAttribute(k + '-opacity', o) }
    for (const k of LOOK) { const v = s.getPropertyValue(k); if (v && !['auto', 'none', 'normal'].includes(v)) to.setAttribute(k, v.replace(/px/g, '')) }
    to.removeAttribute('style'); to.removeAttribute('class');
    for (let i = 0; i < from.children.length; i++) plainly(from.children[i], to.children[i]);
  }
  function alone(fig) {
    const svg = fig.querySelector('.pbox svg'), out = svg.cloneNode(true), NS = 'http://www.w3.org/2000/svg', make = (n, a) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); return e };
    plainly(svg, out);
    const keys = [...fig.querySelectorAll('.plg > span')], top = keys.length ? 30 : 0, ink = rgb(getComputedStyle(fig).color)[0], all = make('svg', { xmlns: NS, viewBox: `0 0 ${W} ${H + top}`, width: W, height: H + top, 'font-family': 'Helvetica, Arial, sans-serif' });
    all.append(make('rect', { width: W, height: H + top, fill: rgb(getComputedStyle(fig.closest('.res, .ex') || document.body).backgroundColor)[0] }));
    let x = M.l;
    for (const k of keys) {
      const s = k.querySelector('svg.key'), name = [...k.childNodes].filter(n => n !== s).map(n => n.querySelector?.('.katex-html') ? n.querySelector('.katex-html').textContent : n.textContent).join(' ').replace(/[\u200b\s]+/g, ' ').trim();
      if (s) { const c = s.cloneNode(true), { width: w, height: h } = s.getBoundingClientRect(); plainly(s, c); c.setAttribute('width', w); c.setAttribute('height', h); c.setAttribute('x', x); c.setAttribute('y', 16 - h / 2); all.append(c); x += w + 6 }
      const t = make('text', { x, y: 20.5, 'font-size': 13, fill: ink }); t.textContent = name; all.append(t); x += name.length * 7 + 22;
    }
    out.setAttribute('y', top); out.setAttribute('width', W); out.setAttribute('height', H); for (const a of ['tabindex', 'role', 'aria-label']) out.removeAttribute(a); out.querySelectorAll('.xh, title').forEach(n => n.remove());
    all.append(out); return new XMLSerializer().serializeToString(all);
  }
  const keep = (blob, name) => { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000) };
  async function save(fig, how) {
    const svg = new Blob([alone(fig)], { type: 'image/svg+xml' }); if (how === 'svg') return keep(svg, 'picture.svg');
    const im = new Image(), u = URL.createObjectURL(svg); im.src = u; await im.decode();
    const k = document.createElement('canvas'); k.width = im.width * 3; k.height = im.height * 3; k.getContext('2d').drawImage(im, 0, 0, k.width, k.height); URL.revokeObjectURL(u);
    k.toBlob(b => keep(b, 'picture.png'), 'image/png');
  }
  function wire(root, E) {
    root.querySelectorAll('figure.plt').forEach(fig => {
      if (!fig.querySelector('.psave')) {
        const d = document.createElement('div'); d.className = 'psave'; d.innerHTML = 'Save picture: <button type="button">SVG</button> <button type="button">PNG</button>'; fig.querySelector('.pbox').after(d);
        d.onclick = e => { const b = e.target.closest('button'); if (b) { e.stopPropagation(); save(fig, b.textContent.toLowerCase()) } };
      }
      const P = store.get(fig.dataset.plot); if (!P) return;
      const svg = fig.querySelector('.pbox svg'), tip = fig.querySelector('.ptip'), xh = fig.querySelector('.xh'), dots = fig.querySelectorAll('.dot');
      if (P.kind === 'map') return wireMap(P, svg, tip);
      const [x0, x1] = P.x, [y0, y1] = P.y, span = x1 - x0;
      const X = x => M.l + (x - x0) / span * (W - M.l - M.r), Y = y => M.t + (y1 - y) / (y1 - y0) * (H - M.t - M.b);
      let cur = null;
      const show = x => {
        cur = Math.min(x1, Math.max(x0, x));
        xh.setAttribute('x1', X(cur)); xh.setAttribute('x2', X(cur));
        tip.replaceChildren();
        const head = document.createElement('div'); head.className = 'th'; head.textContent = `${P.var.replace(/\\/g, '')} = ${num(cur)}`; tip.append(head);
        if (P.kind === 'region') {
          const row = document.createElement('div');
          row.textContent = span1(P.cols[Math.round((cur - x0) / span * (P.cols.length - 1))][1], plainName(P.up)); tip.append(row);
        } else P.series.forEach((s, i) => {
          const q = at(s, cur, span), row = document.createElement('div'), b = document.createElement('b'), k = document.createElement('i');
          k.style.background = `var(--s${i + 1})`; b.textContent = q ? num(q[1]) : '—';
          row.append(k, b); if (P.series.length > 1) row.append(document.createTextNode(' ' + s.plain)); tip.append(row);
          dots[i].setAttribute('cx', q ? X(q[0]) : -9); dots[i].setAttribute('cy', q ? Y(q[1]) : -9);
        });
        tip.hidden = false;
        const box = svg.getBoundingClientRect(), px = (X(cur) / W) * box.width;
        tip.style.left = Math.max(4, px + 12 + tip.offsetWidth > box.width ? px - 12 - tip.offsetWidth : px + 12) + 'px';
      };
      const hide = () => { tip.hidden = true; xh.setAttribute('x1', -9); xh.setAttribute('x2', -9); if (P.kind !== 'region') dots.forEach(d => { d.setAttribute('cx', -9) }) };
      svg.addEventListener('pointermove', e => {
        const box = svg.getBoundingClientRect(), vx = (e.clientX - box.left) / box.width * W;
        if (vx < M.l || vx > W - M.r) return hide();
        show(x0 + (vx - M.l) / (W - M.l - M.r) * span);
      });
      svg.addEventListener('pointerleave', hide);
      svg.addEventListener('blur', hide);
      svg.addEventListener('keydown', e => {
        if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
        e.preventDefault(); show((cur ?? (x0 + x1) / 2) + (e.key === 'ArrowRight' ? 1 : -1) * span / 100);
      });
      svg.addEventListener('focus', () => show(cur ?? (x0 + x1) / 2));
    });
  }
  return { html, wire, alone, num };
})();
