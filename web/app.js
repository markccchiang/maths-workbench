'use strict';
// The frame around the pages: start page, contents, search, and which page is shown.
const GR = (() => {
  const { $, E, store, tex, toast, copy } = Base, NAME = 'Maths Workbench';
  const run = t => `<a class="hx" href="#solve/${encodeURIComponent(t)}" data-run>${E(t)}</a>`;
  const START = [
    ['Integrals', ['int(x^3/(exp(x)-1), x, 0, oo)', 'int(x*y, [x,y], x^2+y^2<1, x>0, y>0)']],
    ['Vector calculus', ['curl([y*z, x^2, x*y], [x,y,z])', 'field([-y, x])']],
    ['Series and limits', ['sum(1/k^4, k, 1, oo)', 'limit((1-cos(x))/x^2, x, 0)']],
    ['Differential equations', ["dsolve(y''+y=sin(x), y(x), y(0)=0, y'(0)=0)"]],
    ['Transforms', ['laplace(t^2*exp(-a*t), t, s)']],
    ['Matrices', ['eigenvectors([[2,1],[1,2]])']],
    ['Equations and inequalities', ['solve(x^4-5*x^2+4, x)', 'solve(abs(x-1)<2*x, x)']],
    ['Largest and smallest values', ['extrema(x*y, [x,y], x^2+y^2=1)']]];
  let index = null, sel = 0;

  // One searchable piece for each paragraph, list item and table row of the guide
  function pieces() {
    const out = [], box = document.createElement('template');
    for (const [id, title, html] of Help.parts) {
      box.innerHTML = html;
      for (const n of box.content.querySelectorAll('.hxs a, p, li, tr')) {
        n.querySelectorAll('a').forEach(a => { const s = document.createElement('span'); s.innerHTML = a.innerHTML; a.replaceWith(s) });      // no link inside a link
        const show = n.tagName === 'TR' ? [...n.cells].map(c => c.innerHTML).join(' &ensp; ') : n.innerHTML;
        n.querySelectorAll('.katex').forEach(k => k.remove());
        const t = n.tagName === 'TR' ? [...n.cells].map(c => c.textContent.trim()).join(': ') : n.textContent.replace(/\s+/g, ' ').trim();
        if (t) out.push({ show, to: n.matches('a') ? n.getAttribute('href') : '#help/' + id, where: n.matches('a') ? 'Example' : title, t, low: (title + ' ' + t).toLowerCase(), run: n.matches('a') });
      }
    }
    return out;
  }
  const cut = (t, w) => { const i = Math.max(0, Math.min(...w.map(x => t.toLowerCase().indexOf(x)).filter(i => i >= 0), t.length) - 60); return (i ? '…' : '') + t.slice(i, i + 180) + (t.length > i + 180 ? '…' : '') };
  function search() {
    index ||= pieces();
    const w = $('#q').value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    const told = Topics.find($('#q').value), found = w.length ? index.filter(r => w.every(x => r.low.includes(x))).map(r => [(r.t.toLowerCase().startsWith(w[0]) ? 4 : 0) + (r.run ? 1 : 2) - Math.min(1, r.t.length / 600), r]).sort((a, b) => b[0] - a[0]).map(x => x[1]) : [];
    $('#count').textContent = w.length ? `${told.length + found.length} result${told.length + found.length === 1 ? '' : 's'}` : ''; sel = 0;
    $('#hits').innerHTML = told.length + found.length ? told.slice(0, 40).map(Topics.hit).join('') + found.slice(0, 60).map(r => `<a class="hit" href="${E(r.to)}"${r.run ? ' data-run' : ''}><div class="hm"><b>${E(r.where)}</b></div><div>${r.run ? `<code>${E(r.t)}</code>` : r.t.length > 260 ? E(cut(r.t, w)) : r.show}</div></a>`).join('') :
      `<p class="none">${w.length ? 'Nothing matches. Try fewer or shorter words.' : 'Type a word, such as a command, a function or a kind of problem.'}</p>`;
    mark();
  }
  const mark = () => document.querySelectorAll('#hits .hit').forEach((n, i) => { n.classList.toggle('sel', i === sel); if (i === sel) n.scrollIntoView({ block: 'nearest' }) });
  const shut = () => { if ($('#search').open) $('#search').close() };
  const find = () => { if (!$('#search').open) $('#search').showModal(); $('#q').focus(); $('#q').select(); search() };

  function home() {
    document.title = NAME; scrollTo(0, 0);
    $('#main').innerHTML = `<div class="col home"><h1>${E(NAME)}</h1><p>A calculator for university mathematics that shows its steps and checks each answer with numbers. It runs on your own computer and sends nothing to the internet.</p>
      <p><a href="#solve">Type a problem</a>, or click one of these. <a href="#help">How to use the solver</a> lists every command.</p>
      ${Topics.cards()}<h2>Try the solver</h2>
      ${START.map(([t, xs]) => `<h3>${E(t)}</h3><div class="hxs">${xs.map(run).join('')}</div>`).join('')}</div>`;
  }
  function route() {
    const h = decodeURIComponent(location.hash.slice(1)), is = p => h === p || h.startsWith(p + '/'); shut();
    $('#solve').toggleAttribute('aria-current', is('solve') || is('help'));
    document.querySelectorAll('#toc a').forEach(a => a.dataset.topic || a.toggleAttribute('aria-current', a.hash === '#' + h));
    Topics.here(h); if (is('topic')) return Topics.open($('#main'), h.slice(6));
    if (is('help')) return Help.open($('#main'), h.slice(5));
    if (is('solve')) return Solve.open($('#main'), h.slice(6));
    home();
  }
  return {
    E, tex, toast, copy, store, name: NAME,
    entry: () => null, card: async () => '',          // entries come only from extra engines (solver/gr/extras/)
    start() {
      $('#toc').innerHTML = '<h2>Theory</h2>' + Topics.list() + `<h2>Solver and guide</h2><details open><summary>Solver</summary><a href="#solve"><span class="w">Solve a problem</span></a></details><details open><summary>Guide</summary>${Help.parts.map(p => `<a href="#help/${p[0]}"><span class="w">${E(p[1])}</span></a>`).join('')}</details>`;
      if (innerWidth <= 860) { $('.shell').classList.add('shut'); $('#menu').setAttribute('aria-expanded', false) }
      let T; $('#q').oninput = () => { clearTimeout(T); T = setTimeout(search, 70) };
      $('#open').onclick = find; $('#close').onclick = shut; $('#theme').onclick = Base.theme;
      $('#menu').onclick = () => { const s = $('.shell').classList.toggle('shut'); $('#menu').setAttribute('aria-expanded', !s) };
      $('#toc').onclick = e => { if (innerWidth <= 860 && e.target.closest('a')) { $('.shell').classList.add('shut'); $('#menu').setAttribute('aria-expanded', false) } };
      document.addEventListener('click', e => { if (e.target.closest('.home [data-run], #hits [data-run]')) Solve.soon() });
      $('#hits').onclick = e => { const a = e.target.closest('a'); if (a && a.hash === location.hash) shut() };
      $('#search').addEventListener('click', e => { if (e.target === $('#search')) shut() });
      addEventListener('keydown', e => { if (e.key === '/' && !/INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName) || (e.metaKey || e.ctrlKey) && e.key === 'k') { e.preventDefault(); find() } });
      $('#q').onkeydown = e => {
        const a = document.querySelectorAll('#hits .hit'); if (!a.length) return;
        if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); sel = Math.max(0, Math.min(a.length - 1, sel + (e.key === 'ArrowDown' ? 1 : -1))); mark() }
        if (e.key === 'Enter') { e.preventDefault(); a[sel].click() }
      };
      addEventListener('hashchange', route); route();
    }
  };
})();
