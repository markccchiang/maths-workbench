'use strict';
// The topic pages (#topic/ID). Their texts and tested formulas are made by solver/gr/topics.py from topics/:
// topics.js has what lists and search need, topics/ID.js the whole page, which is loaded when it is opened.
const Topics = (() => {
  const { $, E, tex, copy } = Base;
  let all = [], index = null; const full = {}, wait = {};
  const load = id => wait[id] ||= new Promise((ok, no) => { const s = document.createElement('script'); s.src = `topics/${id}.js`; s.onload = ok; s.onerror = () => { delete wait[id]; s.remove(); no() }; document.head.append(s) });
  const slug = t => t.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
  const small = t => { try { return katex.renderToString(t, { throwOnError: false, strict: false }) } catch { return E(t) } };
  const run = t => `<a class="hx" href="#solve/${encodeURIComponent(t)}" data-run>${E(t)}</a>`;
  // $formula$, `command`, **bold**, [[page]] and [text](https://…)
  const words = t => t.split(/(\$[^$]+\$|`[^`]+`)/).map(q => q[0] === '$' && q.length > 2 ? small(q.slice(1, -1)) : q[0] === '`' && q.length > 2 ? run(q.slice(1, -1)) :
    E(q).replace(/\[\[([^\]]+)\]\]/g, (m, i) => { const p = all.find(x => x.id === i); return p ? `<a href="#topic/${i}">${E(p.title)}</a>` : '' })
      .replace(/\[([^\]]+)\]\((https:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noreferrer noopener">$1</a>')).join('').replace(/\*\*(.+?)\*\*/g, '<b>$1</b>');
  const isF = b => b.tex !== undefined;
  const formula = b => `<div class="fm" id="t-${slug(b.name)}"><div class="fn"><b>${words(b.name)}</b></div><div class="fb"><div class="ff" tabindex="0">${tex(b.tex)}</div>${b.when.length ? `<p class="fw">for ${b.when.map(small).join(', ')}</p>` : ''}${b.note ? `<p>${words(b.note)}</p>` : ''}</div>
    <div class="fa"><button type="button" data-tex="${E(b.tex)}" title="Copy as LaTeX" aria-label="Copy LaTeX: ${E(b.name)}">LaTeX</button>${b.try ? `<a href="#solve/${encodeURIComponent(b.try)}" data-run title="Solve ${E(b.try)}">Try it</a>` : ''}</div></div>`;
  const draw = (r) => r.plot ? GRPlot.html(r.plot, tex, E) : '';
  function example(b) {
    const r = b.result, mark = r.level === 'twice' ? 'Checked twice' : r.level === 'yes' ? 'Checked' : '';
    return `<div class="ex"><h3>${words(b.title)}</h3><p>${run(b.text)}</p>${r.state === 'diverges' ? `<div class="big">${tex(r.read)}</div><p>No finite value.</p>` : `<div class="big" tabindex="0">${tex(r.statement || (r.answer ? r.read + '=' + r.answer + (r.kind === 'indefinite' ? '+C' : '') : r.read))}</div>`}${
      r.conditions ? `<p>Holds when ${r.conditions.map(small).join(', ')}</p>` : ''}${(r.more || []).map(m => `<p>${words(m)}</p>`).join('')}${b.note ? `<p>${words(b.note)}</p>` : ''}${r.tables ? `<details><summary>Table</summary>${Solve.tables(r)}</details>` : ''}${
      r.worked ? `<details><summary>Steps</summary>${r.checked ? `<p class="hint">${r.checked[0]} of the ${r.checked[1]} statements in these steps were tested by putting numbers in.</p>` : ''}${Solve.tree(r.worked, 0)}</details>` : ''}${r.plot ? `<details><summary>Picture</summary>${draw(r)}</details>` : ''}${mark ? `<p class="hint"><span class="mk ok">${mark}</span> ${E(r.check || '')}</p>` : ''}</div>`;
  }
  // An exercise: one of its versions at a time. The typed answer is compared by numbers (answer.js)
  const problem = (v, hint) => `<div class="big" tabindex="0">${tex(v.read)}</div>${(v.more || []).map(m => `<p>${words(m)}</p>`).join('')}${v.choices ? `<div class="pick" role="group" aria-label="Your answer">${Object.entries(v.choices).map(([k, t]) => `<button type="button" data-pick="${k}">${E(t)}</button>`).join('')}</div>` : `<form class="inp"><input aria-label="Your answer" placeholder="${/^\(.*,/.test(v.right) ? 'Your answer, as [a, b' + (v.right.split(',').length > 2 ? ', c' : '') + ']' : v.free ? 'A potential' : 'Your answer'}" autocomplete="off" autocapitalize="off" spellcheck="false"><button class="pri">Check</button></form>`}<p class="say" role="status"></p>
    <details><summary>Hint</summary><p>${words(hint)}</p></details><details><summary>Answer and steps</summary><div class="big" tabindex="0">${tex(v.statement || v.read + '=' + v.answer)}</div>${Solve.tree(v.worked, 0)}<p>${run(v.text)}</p></details>`;
  const exercise = (b, s, i) => `<div class="ex xr" data-x="${s},${i}" data-v="0"><h3>${words(b.title)}</h3>${b.ask ? `<p>${words(b.ask)}</p>` : ''}<div class="xv">${problem(b.versions[0], b.hint)}</div><button type="button" class="nxt">Another problem like this</button></div>`;
  const block = (b, i, s) => b.k === 'exercise' ? exercise(b, s, i) : isF(b) ? formula(b) : b.k === 'p' ? `<p>${words(b.text)}</p>` : b.k === 'list' ? `<ul>${b.items.map(t => `<li>${words(t)}</li>`).join('')}</ul>` :
    b.k === 'example' ? example(b) : `<div class="tp">${draw(b.result)}${b.note ? `<p class="hint">${words(b.note)}</p>` : ''}</div>`;
  const calc = p => p.keys ? `<form class="calc"><label for="tc">Calculator for this topic</label><div class="inp"><input id="tc" autocomplete="off" autocapitalize="off" spellcheck="false"><button class="pri">Solve</button></div><div class="keys" role="group" aria-label="Commands">${p.keys.split(';').map(k => k.trim()).map(k => `<button type="button" data-k="${E(k)}">${E(k.replace('|', '…'))}</button>`).join('')}</div></form>` : '';
  function open(main, path) {
    const [id, part] = path.split('/'), known = all.find(x => x.id === id), p = full[id];
    if (known && !p) {
      const at = location.hash; document.title = known.title + ' · ' + GR.name; main.innerHTML = `<div class="col"><h1>${E(known.title)}</h1></div>`;
      return void load(id).then(() => { if (location.hash === at) open(main, path) }, () => { if (location.hash === at) main.insertAdjacentHTML('beforeend', '<div class="col"><p class="none">This page could not be loaded. Reload to try again.</p></div>') });
    }
    if (!p) { document.title = GR.name; main.innerHTML = '<div class="col"><p class="none">There is no such page. <a href="#">Back to the start</a></p></div>'; return }
    document.title = p.title + ' · ' + GR.name;
    const near = all.filter(x => x.group === p.group), i = near.findIndex(x => x.id === p.id), a = near[i - 1], z = near[i + 1], tested = p.sections.flatMap(s => s.blocks).filter(isF).length;
    main.innerHTML = `<article class="col topic"><p class="crumb">${E(p.group)}</p><h1>${E(p.title)}</h1><nav class="htoc" aria-label="On this page">${p.sections.map(s => `<a href="#topic/${id}/${slug(s.title)}">${E(s.title)}</a>`).join('')}</nav>
      ${p.sections.map((s, n) => `<section><h2 id="t-${slug(s.title)}">${E(s.title)}</h2>${s.blocks.map((b, i) => block(b, i, n)).join('')}</section>${n ? '' : calc(p)}`).join('')}
      <p class="hint tested">${tested} formulas on this page were tested with numbers, and every command was solved and checked. That is strong evidence, not a proof.</p>
      ${a || z ? `<div class="nav">${a ? `<a href="#topic/${a.id}">← ${E(a.title)}</a>` : '<span></span>'}${z ? `<a href="#topic/${z.id}">${E(z.title)} →</a>` : ''}</div>` : ''}</article>`;
    const box = main.querySelector('.topic'), input = box.querySelector('#tc');
    GRPlot.wire(box, E);
    box.onclick = e => {
      if (e.target.closest('[data-run]')) return Solve.soon();
      const b = e.target.closest('button'); if (!b) return;
      if (b.matches('.nxt')) { const x = b.closest('.xr'), [s, i] = x.dataset.x.split(','), q = p.sections[s].blocks[i]; x.dataset.v = (+x.dataset.v + 1) % q.versions.length; x.querySelector('.xv').innerHTML = problem(q.versions[x.dataset.v], q.hint); (x.querySelector('input') || x.querySelector('[data-pick]')).focus(); return }
      if (b.dataset.pick) { const x = b.closest('.xr'), [s, i] = x.dataset.x.split(','), v = p.sections[s].blocks[i].versions[x.dataset.v], ok = b.dataset.pick === v.right, say = x.querySelector('.say'); x.querySelectorAll('[data-pick]').forEach(q => q.setAttribute('aria-pressed', q === b)); say.textContent = ok ? 'Right.' : 'Not right yet.'; say.className = 'say ' + (ok ? 'yes' : 'no'); return }
      if (b.dataset.tex) copy(b.dataset.tex, 'LaTeX copied');
      if (b.dataset.k) { const k = b.dataset.k, at = k.indexOf('|'); input.value = k.replace('|', ''); input.focus(); input.setSelectionRange(at, at) }
    };
    box.addEventListener('submit', e => {
      const x = e.target.closest('.xr'); if (!x) return; e.preventDefault();
      const [s, i] = x.dataset.x.split(','), v = p.sections[s].blocks[i].versions[x.dataset.v], r = Answer.check(x.querySelector('input').value, v.right, v.letters, v.free), say = x.querySelector('.say');
      say.textContent = r.say; say.className = 'say ' + (r.ok ? 'yes' : r.ok === false ? 'no' : '');
    });
    const f = box.querySelector('.calc'); if (f) f.onsubmit = e => { e.preventDefault(); const t = input.value.trim(); if (t) { Solve.soon(); location.hash = 'solve/' + encodeURIComponent(t) } else input.focus() };
    const n = part && document.getElementById('t-' + part); if (n) { n.scrollIntoView(); if (n.matches('.fm')) n.classList.add('on') } else scrollTo(0, 0);
  }
  // One searchable piece for each page, formula, example and paragraph: {to, where, show, low, rank}
  function pieces() {
    const out = [];
    for (const p of all) {
      out.push({ to: `#topic/${p.id}`, where: p.group, show: `<b>${E(p.title)}</b><br>${words(p.short)}`, low: [p.title, p.group, p.words, p.short].join(' ').toLowerCase(), name: p.title.toLowerCase(), rank: 9 });
      for (const s of p.sections) for (const b of s.blocks) {
        const at = `#topic/${p.id}/` + slug(isF(b) ? b.name : s.title), add = (show, text, name, rank) => out.push({ to: at, where: `${p.title} · ${s.title}`, show, low: text.toLowerCase(), name: (name || '').toLowerCase(), rank });
        if (isF(b)) add(`${E(b.name)}<div class="hf">${tex(b.tex)}</div>`, [b.name, b.words, b.note, b.text, p.title].join(' '), b.name, 7);
        else if (b.k === 'example' || b.k === 'exercise') add(`${E(b.title)}<br><code>${E(b.text)}</code>`, b.title + ' ' + b.text, b.title, 4);
        else for (const t of b.items || (b.k === 'p' ? [b.text] : [])) { const plain = t.replace(/\$[^$]*\$/g, '…').replace(/[*`]/g, ''); add(E(plain.length > 200 ? plain.slice(0, 200) + '…' : plain), plain, '', 2) }
      }
    }
    return out;
  }
  function find(q) {
    const w = q.toLowerCase().split(/\s+/).filter(Boolean); index ||= pieces();
    return w.length ? index.filter(r => w.every(x => r.low.includes(x))).map(r => [r.rank + (w.every(x => r.name.includes(x)) ? 10 : 0), r]).sort((a, b) => b[0] - a[0]).map(x => x[1]) : [];
  }
  const groups = () => [...new Set(all.map(p => p.group))].map(g => [g, all.filter(p => p.group === g)]);
  const list = () => groups().map(([g, P]) => `<details open><summary>${E(g)}</summary>${P.map(p => `<a href="#topic/${p.id}" data-topic="${p.id}"><span class="w">${E(p.title)}</span></a>`).join('')}</details>`).join('');
  const cards = () => groups().map(([g, P]) => `<h3>${E(g)}</h3><div class="tcs">${P.map(p => `<a href="#topic/${p.id}"><b>${E(p.title)}</b><span>${words(p.short)}</span></a>`).join('')}</div>`).join('');
  const hit = r => `<a class="hit" href="${E(r.to)}"><div class="hm"><b>${E(r.where)}</b></div><div>${r.show}</div></a>`;
  return { data: d => { all = d }, page: p => { full[p.id] = p }, open, find, list, cards, hit, here: h => document.querySelectorAll('#toc [data-topic]').forEach(a => a.toggleAttribute('aria-current', h.split('/')[0] === 'topic' && h.split('/')[1] === a.dataset.topic)), count: () => all.length };
})();
