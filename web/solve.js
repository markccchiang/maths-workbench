'use strict';
// The Solver page. It talks to the solver on this computer (solver/start.py); without it the page explains how to start it.
const Solve = (() => {
  const $ = s => document.querySelector(s), { E, tex, toast, copy, store, entry } = GR;
  const EXAMPLES = ['int(x^3/(exp(x)-1), x, 0, oo)', 'int(exp(-a*x^2)*cos(b*x), x, 0, oo)', 'int(1/(a+b*cos(x)), x, 0, 2*pi) for a>b, b>0', 'int(x^2*sqrt(a^2-x^2), x)', 'int(1/(1+x^3), x)', 'sum(1/k^4, k, 1, oo)', 'sum(cos(k*x)/k^2, k, 1, oo) for 0<x<2*pi', 'sum(k^3, k, 1, n)', 'laplace(t^2*sin(w*t), t, s)', 'ilaplace(1/(s^2+2*s+5), s, t)', 'fourier(exp(-a*x^2), x, k)', 'diff(x^x, x)', 'limit((1+a/x)^x, x, oo)', 'taylor(tan(x), x, 0, 7)', 'factor(x^4+4)', 'solve(x^3-6*x^2+11*x-6, x)', 'solve([x+y=10, x-y=2], [x, y])', "dsolve(y''+2*y'+5*y=0, y(x), y(0)=1, y'(0)=0)", "dsolve([x'=2*x+y, y'=x+2*y], [x(t), y(t)], x(0)=1, y(0)=0)", 'eigenvectors([[2,1],[1,2]])', 'inverse([[a,1],[1,a]]) for a>1', 'plot([sin(x), x - x^3/6], x, -pi, pi)', 'plot(tan(x), x, -3, 3)', '\\int_0^1 \\frac{\\ln(1+x)}{1+x^2}\\,dx', '\\sum_{k=0}^{\\infty} \\frac{(-1)^k}{2k+1}'];
  const KEYS = [['π pi', 'pi|', 'pi = 3.1415926535…'], ['∫', 'int(|, x, 0, oo)', 'Definite integral'], ['∫ dx', 'int(|, x)', 'Indefinite integral'], ['Σ', 'sum(|, k, 1, oo)', 'Sum'], ['n!', '!|', 'Factorial'], ['ℒ', 'laplace(|, t, s)', 'Laplace transform'], ['ℒ⁻¹', 'ilaplace(|, s, t)', 'Inverse Laplace transform'], ['ℱ', 'fourier(|, x, k)', 'Fourier transform'], ['d/dx', 'diff(|, x)', 'Derivative'], ['lim', 'limit(|, x, 0)', 'Limit'], ['=', 'solve(|, x)', 'Solve an equation'], ["y′", "dsolve(|, y(x))", 'Differential equation'], ['x′,y′', "dsolve([|, ], [x(t), y(t)])", 'System of differential equations'], ['[ ]', '[[|, ],[ , ]]', 'Matrix'], ['det', 'det(|)', 'Determinant'], ['plot', 'plot(|, x, -5, 5)', 'Plot'], ['field', "field(y' = |)", 'Direction field or phase portrait'], ['xⁿ', '^|', 'Power'], ['√', 'sqrt(|)', 'Square root'], ['a/b', '(|)/()', 'Fraction'], ['eˣ', 'exp(|)', 'Exponential'], ['ln', 'ln(|)', 'Natural logarithm'],
    ['sin', 'sin(|)'], ['cos', 'cos(|)'], ['tan', 'tan(|)'], ['sinh', 'sinh(|)'], ['cosh', 'cosh(|)'], ['arctan', 'atan(|)'], ['∞', 'oo|', 'Infinity'], ['Γ', 'gamma(|)', 'Gamma function'], ['erf', 'erf(|)', 'Error function'],
    ['Jₙ', 'J(0, |)', 'Bessel function J'], ['Kₙ', 'K(0, |)', 'Modified Bessel function K'], ['|x|', 'abs(|)', 'Absolute value'], ['a > 0', ' for a>0|', 'Condition']];
  let text = '', last = null, job = null, online = null, stale = false, turn = 0, timer, auto = false;
  const post = (u, d) => fetch('api/' + u, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(d) }).then(r => r.json());
  const list = a => a.map(tex).join(',&ensp; ');
  async function ping() {
    if (!location.protocol.startsWith('http')) return online = false;
    try { const r = await (await fetch('api/ping')).json(); online = r.ok === true; stale = !!r.stale } catch { online = false } return online;
  }
  const given = r => (r.given.length ? `<p>Given: ${list(r.given)}</p>` : '') + (r.assumed.length ? `<p>Assumed, because you did not say: ${list(r.assumed)}. Add your own after <b>for</b>, as in <code>for a&gt;b</code>.</p>` : '') + (r.whole.length ? `<p>Taken as whole numbers: ${list(r.whole)}</p>` : '');
  async function preview() {
    const me = ++turn, t = text.trim(), box = $('#sread'); if (!box) return;
    if (!t) { box.innerHTML = '<p class="hint">The problem will appear here as you type.</p>'; return }
    let r; try { r = await post('read', { text: t }) } catch { r = { error: 'the solver is not answering' } }
    if (me !== turn || !$('#sread')) return;
    $('#sread').innerHTML = r.error ? `<p class="hint">Not readable yet: ${E(r.error)}.</p>` : `<div class="big">${tex(r.read)}</div><div class="hint">${/(^|[^A-Za-z\\])(pi|Pi|PI)(?![A-Za-z])|\\pi(?![A-Za-z])|π/.test(t) ? '<p>π = 3.1415926535…, used as the exact number</p>' : ''}${given(r)}</div>`;
  }
  const word = t => E(t).replace(/\$([^$]+)\$/g, (m, f) => tex(f.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&')));
  const links = a => a.map(i => { const r = entry(i); return `<a href="#${encodeURIComponent(i)}">${E(r ? r[1] : i)}</a>` }).join(', ');
  const WHAT = { value: ['The expression as typed, worked out with mpmath', 'This answer'], integral: ['Integral, computed numerically', 'This answer'], indefinite: ['Integrand', 'Derivative of this answer'], sum: ['Sum, added up numerically', 'This answer'], transform: ['Transform, computed numerically', 'This answer'], ilaplace: ['The given F(s)', 'Transform of this answer, computed numerically'] };
  const samples = (r, both) => r.samples.length ? `<table class="chk"><thead><tr>${r.samples[0].at ? '<th>At</th>' : ''}<th>${(r.columns || WHAT[r.kind])[0]}</th>${both && (r.columns || WHAT[r.kind])[1] ? `<th>${(r.columns || WHAT[r.kind])[1]}</th>` : ''}</tr></thead><tbody>${r.samples.map(s => `<tr>${r.samples[0].at ? `<td>${tex(s.at)}</td>` : ''}<td>${E(s.integral)}</td>${both && (r.columns || WHAT[r.kind])[1] ? `<td>${E(s.answer)}</td>` : ''}</tr>`).join('')}</tbody></table>` : '';
  const markOf = r => r.check ? { twice: ['ok', 'Checked twice', E(r.check)], yes: ['ok', 'Checked', E(r.check)], partial: ['part', 'Partly checked', E(r.check)] }[r.level] : { twice: ['ok', 'Checked twice', r.kind === 'indefinite' ? 'The derivative of the answer equals the integrand, and its change between two points matches the integral computed numerically.' : r.kind === 'ilaplace' ? 'The Laplace transform of the answer, computed numerically, equals the given function, and a numerical inversion of the function agrees with the answer.' : `The answer matches two separate numerical calculations of the ${noun(r)}, the second by ${E(r.second)}.`], yes: ['ok', 'Checked', r.kind === 'indefinite' ? 'The derivative of the answer equals the integrand at the values below.' : r.kind === 'ilaplace' ? 'The Laplace transform of the answer, computed numerically, equals the given function.' : `The answer matches a numerical calculation of the ${noun(r)}.`], partial: ['part', 'Partly checked', 'The answer matched, but only at some of the values that were tried.'] }[r.level];
  // tables of a step-by-step method: numbers, with headings in LaTeX
  const tables = r => (r.tables || []).map(t => `<h3>${E(t.title)}</h3><div class="tw"><table class="chk"><thead><tr>${t.head.map(h => `<th>${tex(h)}</th>`).join('')}</tr></thead><tbody>${t.rows.map(q => `<tr>${q.map(v => `<td>${v === null ? '' : GRPlot.num(v)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>${t.note ? `<p class="hint">${E(t.note)}</p>` : ''}`).join('');
  function show(r) {
    if (r.error) return `<div class="res bad"><p>${E(r.error[0].toUpperCase() + r.error.slice(1))}.</p></div>`;
    if (r.state === 'solved') {
      const mark = markOf(r);
      return `<div class="res"><div class="rh"><span class="mk ${mark[0]}">${mark[1]}</span><span class="act2"><button type="button" data-s="latex">Copy LaTeX</button><button type="button" data-s="plain">Copy text</button>${r.code && r.code.sympy ? '<button type="button" data-s="sympy" title="Copy as SymPy code (Python)">SymPy</button>' : ''}${r.code && r.code.maxima ? '<button type="button" data-s="maxima" title="Copy as Maxima input">Maxima</button>' : ''}</span></div>
        <div class="big">${tex(r.statement || r.read + '=' + r.answer + (r.kind === 'indefinite' ? '+C' : ''))}</div>${r.conditions.length ? `<p>Holds when ${list(r.conditions)}</p>` : ''}${(r.more || []).map(m => `<p>${word(m)}</p>`).join('')}${r.cases && r.cases.length ? `<p class="cases">Other cases: ${r.cases.map(c => `<button type="button" data-ex="${E(c.text)}" title="Solve this case">${tex(c.when)}</button>`).join(' ')}</p>` : ''}${r.assumed.length ? `<p class="hint">Assumed: ${list(r.assumed)}</p>` : ''}${tables(r)}
        <h3>How it was found</h3><ol>${r.steps.map(s => `<li>${word(s[0].toUpperCase() + s.slice(1))}</li>`).join('')}<li>${r.entries.length ? `Use ${r.entries.length > 1 ? 'entries' : 'entry'} ${links(r.entries)}${EDITION.citeOf}${r.letters ? ', setting its letters to ' + tex(r.letters) : ''}` : `${r.found || (r.kind === 'sum' ? 'Added up' : 'Integrated')} by ${E(r.engine)}`}</li>${(r.after || []).map(s => `<li>${word(s[0].toUpperCase() + s.slice(1))}</li>`).join('')}</ol>${r.also ? `<p class="hint">${EDITION.alsoForm}, entry ${links([r.also.entry])}, but it holds only when ${list(r.also.conditions)}.</p>` : ''}${r.entries.length ? `<div class="from" data-ids="${E(r.entries.slice(0, 3).join(' '))}"></div>` : ''}${worked(r)}
        ${r.plot ? GRPlot.html(r.plot, tex, E) : ''}${r.note ? `<p class="hint">${E(r.note)}</p>` : ''}${r.definition ? `<p class="hint">${E(r.transform[0].toUpperCase() + r.transform.slice(1))}, as defined here: ${tex(r.definition)}</p>` : ''}<h3>Check</h3><p>${mark[2]}</p>${samples(r, true)}<p class="hint">Solved in ${r.seconds} s. A numerical check is strong evidence, not a proof.</p><div class="whole"><span>Whole solution</span><button type="button" data-w="md" title="Copy the problem, answer, steps and check as Markdown">Copy as Markdown</button><button type="button" data-w="tex" title="Copy as a LaTeX document">Copy as LaTeX</button><button type="button" data-w="print">Print</button></div></div>`;
    }
    if (r.state === 'plot') return `<div class="res"><div class="big">${tex(r.read)}</div>${GRPlot.html(r.plot, tex, E)}${r.kind === 'map' ? '' : '<p class="hint">Points worked out with mpmath; gaps are where the function is not real or not defined, and lines break at poles. The vertical range leaves out the far tails.</p>'}${r.worked ? `<h3>Equilibria</h3>${tree(r.worked, 0)}` : ''}</div>`;
    if (r.state === 'region') return `<div class="res"><div class="big">${tex(r.read)}</div>${r.words ? `<p>${E(r.words)}</p>` : ''}${GRPlot.html(r.plot, tex, E)}<p class="hint">Points on a dashed line do not belong to the region; points on a solid line do, where the other inequalities hold.</p>${
      r.parts.length ? `<h3>The region by limits</h3>${r.parts.map(q => `<div class="big">${tex(q)}</div>`).join(r.parts.length > 1 ? '<p class="hint">or</p>' : '')}<p class="hint">Compared with the inequalities at several hundred points. Whether the ends belong is told by the lines in the picture.</p>` : ''}${
      r.corners.length ? `<h3>Corners</h3><p>${r.corners.map(q => tex(q)).join(',&ensp; ')}</p>` : ''}${
      r.area ? `<h3>Area</h3><p>${r.area === 'infinite' ? 'The area is infinite.' : `About ${E(r.area)}. For a formula with steps, type <code>${E(r.integral)}</code>.`}</p>` : ''}</div>`;
    if (r.state === 'numeric') return `<div class="res"><div class="rh"><span class="mk part">Numerical solution</span></div><div class="big">${tex(r.read)}</div><p>No formula was found that passes the check. ${r.words.map(E).join(' ')}</p>${GRPlot.html(r.plot, tex, E)}</div>`;
    if (r.state === 'diverges') return `<div class="res"><div class="rh"><span class="mk part">No finite value</span></div><div class="big">${tex(r.read)}</div><p>This ${noun(r)} ${E(r.reason || 'diverges')}.</p></div>`;
    const maybe = r.unchecked ? `<h3>Unconfirmed formula</h3><p>${E(r.engine)} gave this, but it did not pass the check${r.entries.length ? ` (entry ${links(r.entries)})` : ''}. Do not rely on it.</p><div class="big">${tex(r.unchecked)}</div>` : '';
    if (r.state === 'number') return `<div class="res"><div class="rh"><span class="mk part">Number only</span></div><div class="big">${tex(r.read)}</div><p>No formula was found. The numerical value is:</p>${samples(r)}${r.note ? `<p class="hint">${E(r.note)}</p>` : ''}${maybe}</div>`;
    return `<div class="res"><div class="rh"><span class="mk part">Not solved</span></div><div class="big">${tex(r.read)}</div><p>${r.noun ? `No ${E(r.noun)} was found that passes the check` : `No formula was found${r.kind === 'indefinite' ? '' : `, and the ${noun(r)} could not be computed numerically`}`}${r.reason ? ` (${E(r.reason)})` : ''}.</p>${maybe}</div>`;
  }
  const unE = s => String(s).replace(/<[^>]+>/g, '').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, '&');
  const cap = s => s[0].toUpperCase() + s.slice(1);
  function parts(r, t) {   // the solution as plain pieces, for Markdown and LaTeX
    const m = markOf(r), cols = r.columns || WHAT[r.kind] || [];
    const found = [...r.steps.map(cap), r.entries.length ? `Use ${r.entries.length > 1 ? 'entries' : 'entry'} ${r.entries.join(', ')}${EDITION.citeOf}${r.letters ? ', setting its letters to $' + r.letters + '$' : ''}` : `${r.found || (r.kind === 'sum' ? 'Added up' : 'Integrated')} by ${r.engine}`, ...(r.after || []).map(cap), ...(r.also ? [`${EDITION.alsoForm}, entry ${r.also.entry}, but it holds only when $${r.also.conditions.join('$, $')}$`] : [])];
    return { t, ans: r.statement || r.read + '=' + r.answer + (r.kind === 'indefinite' ? '+C' : ''), conds: r.conditions, more: (r.more || []).concat(r.cases && r.cases.length ? ['Other cases, with answers of their own: ' + r.cases.map(c => '$' + c.when + '$').join('; ')] : []), assumed: r.assumed, tables: r.tables || [], found, worked: r.worked || [],
      check: m[1] + '. ' + unE(m[2]), cols: [r.samples.length && r.samples[0].at ? 'At' : null, cols[0], cols[1]].filter(Boolean),
      rows: r.samples.map(x => [x.at ? '$' + x.at + '$' : null, x.integral, cols[1] ? x.answer : null].filter(v => v != null)), seconds: r.seconds };
  }
  function markdown(p) {
    const out = ['# Solution', '', 'Problem: `' + p.t + '`', '', '$$' + p.ans + '$$', ''];
    if (p.conds.length) out.push('Holds when ' + p.conds.map(c => '$' + c + '$').join(', '), '');
    p.more.forEach(m => out.push(m, ''));
    if (p.assumed.length) out.push('Assumed: ' + p.assumed.map(c => '$' + c + '$').join(', '), '');
    p.tables.forEach(t => out.push('## ' + t.title, '', '| ' + t.head.map(h => '$' + h + '$').join(' | ') + ' |', '|' + t.head.map(() => ' --- |').join(''), ...t.rows.map(q => '| ' + q.map(v => v === null ? '' : GRPlot.num(v)).join(' | ') + ' |'), '', ...(t.note ? [t.note, ''] : [])));
    out.push('## How it was found', '', ...p.found.map((f, i) => `${i + 1}. ${f}`), '');
    const steps = (ns, d) => ns.forEach((n, i) => { out.push(`${'   '.repeat(d)}${i + 1}. ${n.t}${n.e ? ` (entry ${n.e}${EDITION.citeOf})` : ''}`); steps(n.s, d + 1) });
    if (p.worked.length) { out.push('## Worked steps', ''); steps(p.worked, 0); out.push('') }
    out.push('## Check', '', p.check, '');
    if (p.rows.length) out.push('| ' + p.cols.join(' | ') + ' |', '|' + p.cols.map(() => ' --- |').join(''), ...p.rows.map(r => '| ' + r.join(' | ') + ' |'), '');
    out.push(`Solved in ${p.seconds} s. A numerical check is strong evidence, not a proof.`, '');
    return out.join('\n');
  }
  function latexdoc(p) {
    const esc = s => s.replace(/[\\&%#_{}$~^]/g, c => ({ '\\': '\\textbackslash{}', '~': '\\textasciitilde{}', '^': '\\textasciicircum{}' })[c] || '\\' + c);
    const txt = s => s.split(/(\$[^$]+\$)/).map(u => u.startsWith('$') && u.endsWith('$') && u.length > 1 ? u : esc(u)).join('');
    const out = ['\\documentclass{article}', '\\usepackage{amsmath,amssymb}', '\\usepackage[margin=2.5cm]{geometry}', '\\begin{document}', '\\section*{Solution}', '',
      'Problem: \\texttt{' + esc(p.t) + '}', '\\[', p.ans, '\\]'];
    if (p.conds.length) out.push('Holds when ' + p.conds.map(c => '$' + c + '$').join(', ') + '.', '');
    p.more.forEach(m => out.push(txt(m), ''));
    if (p.assumed.length) out.push('Assumed: ' + p.assumed.map(c => '$' + c + '$').join(', ') + '.', '');
    const sup = v => v === null ? '' : GRPlot.num(v).replace(/·10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)/, (m, e) => ' \\cdot 10^{' + [...e].map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'.indexOf(c)).map(i => i < 0 ? '-' : i).join('') + '}');
    p.tables.forEach(t => out.push('\\subsection*{' + esc(t.title) + '}', '{\\small\\begin{tabular}{' + 'r'.repeat(t.head.length) + '}', t.head.map(h => '$' + h + '$').join(' & ') + ' \\\\ \\hline', ...t.rows.map(q => q.map(v => v === null ? '' : '$' + sup(v) + '$').join(' & ') + ' \\\\'), '\\end{tabular}}', '', ...(t.note ? [esc(t.note), ''] : [])));
    out.push('\\subsection*{How it was found}', '\\begin{enumerate}', ...p.found.map(f => '  \\item ' + txt(f)), '\\end{enumerate}');
    const steps = (ns, d) => { out.push('  '.repeat(d) + '\\begin{enumerate}'); ns.forEach(n => { out.push('  '.repeat(d + 1) + '\\item ' + txt(n.t) + (n.e ? ` (entry ${n.e}${EDITION.citeOf})` : '')); if (n.s.length) d < 3 ? steps(n.s, d + 1) : n.s.forEach(c => out.push('  '.repeat(d + 1) + txt(c.t))) }); out.push('  '.repeat(d) + '\\end{enumerate}') };
    if (p.worked.length) { out.push('\\subsection*{Worked steps}'); steps(p.worked, 0) }
    out.push('\\subsection*{Check}', txt(p.check), '');
    if (p.rows.length) out.push('\\begin{tabular}{' + 'l'.repeat(p.cols.length) + '}', p.cols.map(esc).join(' & ') + ' \\\\ \\hline', ...p.rows.map(r => r.map(txt).join(' & ') + ' \\\\'), '\\end{tabular}', '');
    out.push(`\\medskip\\noindent Solved in ${p.seconds} s. A numerical check is strong evidence, not a proof.`, '', '\\end{document}', '');
    return out.join('\n');
  }
  const tree = (ns, d) => `<ol class="wk">${ns.map(n => `<li><div class="wt">${word(n.t)}${n.e ? ` <span class="cite">(entry ${links([n.e])}${EDITION.citeOf})</span>` : ''}</div>${n.s.length ? d ? `<details><summary>Show how</summary>${tree(n.s, d + 1)}</details>` : tree(n.s, d + 1) : ''}</li>`).join('')}</ol>`;
  const worked = r => r.worked && r.worked.length ? `<h3>Worked steps</h3><p class="hint">${r.how ? E(r.how) : r.entries.length ? EDITION.citedWorked : 'One way to reach this answer by standard rules, worked out by SymPy. Its result was compared with the checked answer.'}${r.checked ? ` ${r.checked[0]} of the ${r.checked[1]} statements in these steps were tested by putting numbers in${r.checked[0] < r.checked[1] ? '; the others could not be read back' : ''}.` : ''}</p>${tree(r.worked, 0)}` : r.withheld ? `<p class="hint">${E(r.withheld)}</p>` : '';
  async function cited(o, r) {   // the entries used
    const f = o.querySelector('.from'); if (!f) return;
    const cs = (await Promise.all(f.dataset.ids.split(' ').map(i => GR.card(i)))).filter(Boolean);
    if (cs.length && f.isConnected) f.innerHTML = `<p class="hint">${cs.length > 1 ? 'These entries' : 'The entry'}${EDITION.entriesAs}${r.letters ? ' (before its letters are set)' : ''}:</p>${cs.join('')}`;
  }
  const put = r => { const o = $('#sout'); o.innerHTML = show(r); GRPlot.wire(o, E); cited(o, r) };
  const noun = r => r.noun || (r.kind === 'sum' ? 'sum' : r.kind === 'transform' ? 'transform' : r.kind === 'value' ? 'expression' : 'integral');
  const busy = on => { const b = $('#sgo'); if (b) { b.textContent = on ? 'Stop' : 'Solve'; b.classList.toggle('stop', on) } };
  async function go() {
    if (job) { const id = job; job = null; busy(false); $('#sout').innerHTML = ''; post('cancel', { id }).catch(() => { }); return }
    const t = text.trim(); if (!t) return $('#stext').focus();
    last = null; let j; try { j = await post('solve', { text: t }) } catch { j = { error: 'the solver is not answering. Start it again and reload this page' } }
    if (j.error) { last = { t, r: j }; put(j); return }
    const id = job = j.id; busy(true); history.replaceState(null, '', '#solve/' + encodeURIComponent(t));
    remember(t, null);
    for (let n = 0; job === id; n++) {
      let s; try { s = await (await fetch('api/job/' + id)).json() } catch { s = { done: true, result: { error: 'the solver stopped' } } }
      if (job !== id) return;
      if (s.done || s.error) { job = null; last = { t, r: s.result || s }; remember(t, last.r); if ($('#sout')) { busy(false); put(last.r); recent() } return }
      if ($('#sout')) { busy(true); $('#sout').innerHTML = s.waiting ? `<div class="res"><p><span class="spin"></span>Waiting for a turn: ${s.waiting === 1 ? 'next in line' : `${s.waiting - 1} ahead`}.</p><p class="hint">The solver works on two problems at a time, and this one starts as soon as one of them finishes. Stop takes it out of the line.</p></div>` : `<div class="res" ><p><span class="spin"></span>${EDITION.searching} ${Math.floor(s.seconds)} s</p><p class="hint">Most problems take a few seconds; hard ones can take up to about a minute.</p></div>` }
      await new Promise(f => setTimeout(f, n < 8 ? 250 : 700));
    }
  }
  const chips = a => a.map(t => `<button type="button" data-ex="${E(t)}">${E(t)}</button>`).join('');
  // History: the last 20 problems, with how each ended, kept in this browser only.
  const past = () => store.get('grHistory') || (store.get('grSolved') || []).map(t => ({ t }));
  const LABEL = { twice: ['ok', 'Checked twice'], yes: ['ok', 'Checked'], partial: ['part', 'Partly checked'] };
  function ending(r) {
    if (!r) return null; if (r.error) return r.error === 'stopped' ? ['part', 'Stopped'] : ['part', 'Error'];
    return r.state === 'solved' ? LABEL[r.level] : { plot: ['ok', 'Plot'], diverges: ['part', 'No finite value'], number: ['part', 'Number only'], numeric: ['part', 'Numerical solution'] }[r.state] || ['part', 'Not solved'];
  }
  function remember(t, r) {
    const old = past().find(x => x.t === t) || {}, h = past().filter(x => x.t !== t);
    h.unshift(r ? { t, mark: ending(r), ans: r.state === 'solved' && r.answer && r.answer.length < 400 ? r.answer : '' } : { ...old, t });
    gone = null; store.set('grHistory', h.slice(0, 20));
  }
  let gone = null;                                         // the item removed last and its place, for Undo
  function remove(t) {       // by its text: another tab may have changed the list
    const a = past(), i = a.findIndex(x => x.t === t); if (i < 0) return recent();
    gone = { i, x: a.splice(i, 1)[0] }; store.set('grHistory', a); recent();
    const next = document.querySelectorAll('#srec [data-del]'); (next[Math.min(i, next.length - 1)] || $('#srec [data-undo]')).focus();      // the keyboard stays in the list
  }
  function bring() {
    const { i, x } = gone, a = past().filter(y => y.t !== x.t); a.splice(i, 0, x); gone = null; store.set('grHistory', a.slice(0, 20)); recent(); document.querySelectorAll('#srec [data-ex]')[i]?.focus();
  }
  function recent() {
    const a = past(), n = $('#srec'); if (!n) return;
    const undo = gone ? '<span class="hint" role="status">Removed. <button type="button" class="lnk" data-undo>Undo</button></span>' : '';
    n.innerHTML = a.length || gone ? `<div class="hh"><h3>History</h3>${undo}${a.length ? '<button type="button" class="lnk" data-clear>Clear</button>' : ''}</div><ol class="hist">${a.map(x => `<li><button type="button" data-ex="${E(x.t)}" title="Solve again"><code>${E(x.t)}</code>${x.mark ? `<span class="mk ${x.mark[0]}">${E(x.mark[1])}</span>` : ''}${x.ans ? `<span class="ha">${tex(x.ans)}</span>` : ''}</button><button type="button" class="hx1" data-del="${E(x.t)}" title="Remove from the history" aria-label="Remove ${E(x.t)} from the history">×</button></li>`).join('')}</ol><p class="hint">Kept only in this browser.</p>` : '';
  }
  function set(t) { text = t; const b = $('#stext'); b.value = t; grow(); preview() }
  const grow = () => { const b = $('#stext'); b.style.height = 'auto'; b.style.height = b.scrollHeight + 2 + 'px'; $('#sclear').disabled = !b.value };
  function clear() {   // typed away, not set, so that undo brings it back
    const b = $('#stext'); b.focus(); b.select();
    if (!document.execCommand('delete') || b.value) b.value = '';
    clearTimeout(timer); set('');
  }
  function insert(t) {
    const b = $('#stext'), i = t.indexOf('|'), a = b.selectionStart, z = b.selectionEnd, mid = b.value.slice(a, z), whole = t.slice(0, i) + mid + t.slice(i + 1);
    b.focus(); b.setRangeText(whole, a, z, 'end'); b.selectionStart = b.selectionEnd = a + i + mid.length; text = b.value; grow(); preview();
  }
  async function open(main, hash) {
    document.title = 'Solver · ' + GR.name; const want = hash ? hash : ''; scrollTo(0, 0);
    if (online !== true) await ping();
    if (!/^#solve(\/|$)/.test(location.hash)) return;
    if (!online) {
      main.innerHTML = `<div class="col solvepg"><h1>Solver</h1><p>The solver is not running. The rest of the site works without it.</p><p>To start it on a Mac, double-click <b>Start solver.command</b> in the project folder. Or open Terminal in that folder and run:</p><pre>solver/.venv/bin/python solver/start.py</pre><p>It opens this page in your browser. It runs only on this computer and sends nothing to the internet.</p><p><button type="button" class="pri" id="again">Try again</button></p><p><a href="#help">How to use the solver</a></p></div>`;
      $('#again').onclick = () => open(main, hash); return;
    }
    if (want) text = want;
    main.innerHTML = `<div class="col solvepg"><div class="sh"><h1>Solver</h1><a href="#help">How to use the solver</a></div>${stale ? '<p class="hint" id="sold">The solver’s code has changed since it was started. Start it again to use the new version.</p>' : ''}
      <label for="stext">Type an integral, a sum, a transform, a derivative, a limit, a series, an expression to simplify, factor or expand, equations, a differential equation, a matrix problem, vector calculus, largest and smallest values, a plot, or just a value to work out, such as cos(pi) + sin(pi/2) or 5!. Integrals and sums may also be typed in LaTeX, and common problems in words, such as integral of x^2 from 0 to 1.</label>
      <div class="inp"><textarea id="stext" rows="1" spellcheck="false" autocomplete="off" autocapitalize="off" placeholder="int(x^3/(exp(x)-1), x, 0, oo)"></textarea><button type="button" class="pri" id="sgo">Solve</button></div>
      <div class="keys" role="group" aria-label="Symbols">${KEYS.map(k => `<button type="button" data-k="${E(k[1])}" ${k[2] ? `title="${k[2]}" aria-label="${k[2]}"` : ''}>${E(k[0])}</button>`).join('')}<button type="button" id="sclear" title="Clear the problem" aria-label="Clear the problem">Clear</button></div>
      <div id="sread" aria-live="polite"></div><div id="sout" aria-live="polite"></div>
      <h3>Examples</h3><div class="chips">${chips(EXAMPLES)}</div><div id="srec"></div></div>`;
    const b = $('#stext'); b.value = text; grow(); preview(); recent(); if (last && last.t === text.trim()) put(last.r); if (job) busy(true);
    b.oninput = () => { text = b.value; grow(); clearTimeout(timer); timer = setTimeout(preview, 200) };
    b.onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); if (!job) go() } };
    $('#sgo').onclick = go; $('#sclear').onclick = clear; if (matchMedia('(hover:hover)').matches) b.focus();
    if (auto && want) { auto = false; if (job) go(); go() }
    $('.solvepg').onclick = e => {
      const q = e.target.closest('button'); if (!q) return;
      if (q.dataset.k) insert(q.dataset.k); if (q.dataset.ex) { if (job) go(); set(q.dataset.ex); go() }
      if (q.dataset.w) {
        const w = q.dataset.w;
        if (w === 'print') {
          const res = $('#sout .res');
          let n = res.querySelector('.ponly'); if (!n) { n = document.createElement('p'); n.className = 'ponly'; res.prepend(n) }
          n.innerHTML = `Problem: <code>${E(last.t)}</code>`;
          document.querySelectorAll('#sout .wk details').forEach(d => d.open = true); window.print(); return;
        }
        const p = parts(last.r, last.t);
        copy(w === 'md' ? markdown(p) : latexdoc(p), w === 'md' ? 'Solution copied as Markdown' : 'Solution copied as a LaTeX document');
        return;
      }
      if (q.dataset.s) { const s = q.dataset.s; copy(s === 'latex' ? last.r.read + ' = ' + last.r.answer : s === 'plain' ? last.r.plain : last.r.code[s], s === 'sympy' ? 'SymPy code copied' : s === 'maxima' ? 'Maxima input copied' : 'Answer copied') }
      if (q.dataset.del) return remove(q.dataset.del);
      if (q.dataset.undo !== undefined) return bring();
      if (q.dataset.clear !== undefined) { gone = null; store.set('grHistory', []); recent() }
    };
  }
  return { open, tree, tables, soon: () => { auto = true } };
})();
