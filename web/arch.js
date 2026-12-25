'use strict';
// Diagrams of how the solver is built, as plain SVG. The Help page shows them inline (themed by app.css);
// converter/archsvg.mjs writes them as standalone files for the docs. One source for both.
const Arch = (() => {
  const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const LH = 17;                                           // line height inside boxes

  // a box: the first line is the title, the rest are small notes; kind '' | 'acc' (the step that matters) | 'dash' (optional)
  function box(x, y, w, h, lines, kind = '') {
    const top = y + h / 2 - (lines.length - 1) * LH / 2 + 5;
    return `<rect class="db${kind ? ' d' + kind : ''}" x="${x}" y="${y}" width="${w}" height="${h}" rx="9"/>` +
      lines.map((t, i) => `<text class="${i ? 'ds' : 'dt'}" x="${x + w / 2}" y="${top + i * LH}" text-anchor="middle">${esc(t)}</text>`).join('');
  }
  // a group: a dashed frame with a label in its top left corner
  const group = (x, y, w, h, label) => `<rect class="dg" x="${x}" y="${y}" width="${w}" height="${h}" rx="14"/><text class="dh" x="${x + 16}" y="${y + 22}">${esc(label)}</text>`;
  // an arrow along points [[x,y],…], with an optional label at (lx, ly)
  const arrow = (id, pts, label, lx, ly, anchor = 'middle') => `<polyline class="dl" points="${pts.map(p => p.join(',')).join(' ')}" marker-end="url(#${id}-a)"/>` +
    (label ? `<text class="dk" x="${lx}" y="${ly}" text-anchor="${anchor}">${esc(label)}</text>` : '');
  const svg = (id, w, h, title, body) => `<svg xmlns="http://www.w3.org/2000/svg" class="arch" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(title)}">` +
    `<defs><marker id="${id}-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="dm" d="M0,0 L10,5 L0,10 z"/></marker></defs>${body}</svg>`;

  const ED = typeof EDITION !== 'undefined' ? EDITION : require('./edition.js');      // what this edition says about itself
  // 1. The whole system: what is built once (when the edition builds anything), and what runs when you solve
  const overview = () => {
    const B = ED.built, lift = B ? 0 : 206;              // without the first row the rest moves up
    return svg('ov', 960, B ? 440 : 226, ED.overviewTitle, [
      ...(B ? [group(20, 16, 920, 168, B.group), ...B.boxes.map(q => box(...q)), ...B.arrows.map(([pts, ...rest]) => arrow('ov', pts, ...rest))] : []),
      lift ? `<g transform="translate(0 -${lift})">` : '',
      group(20, 214, 920, 210, ED.solveGroup),
      box(50, 266, 200, 116, ['Browser', 'Solver page, Help,', 'answers and plots']),
      box(380, 266, 200, 116, ['Solver server', 'solver/start.py', 'reads, runs, checks'], 'acc'),
      box(710, 266, 200, 116, ED.engineBox),
      arrow('ov', [[250, 306], [376, 306]], 'problem', 313, 296),
      arrow('ov', [[380, 346], [254, 346]], 'checked answer', 317, 368),
      arrow('ov', [[580, 306], [706, 306]], 'problem', 643, 296),
      arrow('ov', [[710, 346], [584, 346]], 'candidates', 647, 368),
      ...(B ? B.down.map(([pts, ...rest]) => arrow('ov', pts, ...rest)) : []),
      lift ? '</g>' : '',
    ].join(''));
  };

  // 2. One problem, from the text to the answer
  const ENG = ED.engineList;
  const solve = () => svg('sv', 1020, 430, 'Solving one problem: the text is read into a problem; ' + ED.engineAll + ' all work on it at once; every candidate answer is checked with numbers and then by a second, independent calculation; the simplest answer that passes both is shown.', [
    box(20, 160, 150, 96, ['Read', 'plain text or LaTeX,', 'letters, conditions']),
    group(212, 16, 214, 398, ''),
    ...ENG.map((e, i) => box(232, 40 + i * 92, 174, 70, e)),
    `<text class="dh" x="319" y="404" text-anchor="middle">all at once, one process each</text>`,
    arrow('sv', [[170, 208], [196, 208], [196, 75], [228, 75]]), arrow('sv', [[196, 208], [196, 167], [228, 167]]),
    arrow('sv', [[196, 208], [196, 259], [228, 259]]), arrow('sv', [[196, 208], [196, 351], [228, 351]]),
    ...[75, 167, 259, 351].map(y => `<polyline class="dl" points="406,${y} 440,${y} 440,208"/>`),
    arrow('sv', [[440, 208], [506, 208]], 'answers', 473, 198),
    box(510, 160, 150, 96, ['Check', 'with numbers at', 'test values'], 'acc'),
    box(720, 160, 150, 96, ['Confirm', 'a second, separate', 'calculation'], 'acc'),
    box(900, 160, 110, 96, ['Present', 'simplest one,', 'steps, plot']),
    arrow('sv', [[660, 208], [716, 208]], 'passes', 688, 198),
    arrow('sv', [[870, 208], [896, 208]]),
    box(510, 322, 360, 62, ['Unconfirmed', 'shown apart, marked not to be relied on'], 'dash'),
    arrow('sv', [[585, 256], [585, 318]], 'fails', 595, 292, 'start'),
    arrow('sv', [[795, 256], [795, 318]], 'disagrees', 805, 292, 'start'),
    `<text class="dk" x="510" y="72">The first answer to pass both wins; the solver waits</text><text class="dk" x="510" y="90">2 s more for a simpler one. At most 30 s in all.</text>`,
  ].join(''));

  // 3. Processes: why a slow or stuck engine cannot hold up the page
  const processes = () => svg('pr', 1000, 360, 'Processes: the browser talks only to the server on 127.0.0.1. A reader process shows the problem as you type; each problem gets its own runner process, taken from a spare that is already loaded, with one process per engine; Stop ends the runner.', [
    box(20, 130, 160, 120, ['Browser', 'Solver page']),
    box(310, 130, 180, 120, ['Server', 'start.py, 127.0.0.1', 'hands out the work'], 'acc'),
    arrow('pr', [[180, 160], [306, 160]], 'as you type', 243, 150),
    arrow('pr', [[180, 194], [306, 194]], 'solve, poll, stop', 243, 184),
    arrow('pr', [[310, 228], [184, 228]], 'result', 247, 248),
    box(590, 24, 180, 72, ['Reader process', 'live preview, 8 s limit']),
    box(590, 140, 180, 100, ['Runner process', 'one per problem,', 'at most two at once']),
    box(590, 276, 180, 62, ['Spare runner', 'loaded and waiting'], 'dash'),
    arrow('pr', [[490, 160], [540, 160], [540, 60], [586, 60]], 'read', 548, 112, 'start'),
    arrow('pr', [[490, 194], [586, 194]], 'problem', 538, 184),
    arrow('pr', [[680, 276], [680, 244]], 'takes over', 690, 264, 'start'),
    group(820, 24, 160, 316, ''),
    `<text class="dh" x="900" y="330" text-anchor="middle">the team</text>`,
    box(836, 44, 128, 54, [ED.firstOfTeam]), box(836, 112, 128, 54, ['SymPy']), box(836, 180, 128, 54, ['Maxima']),
    box(836, 250, 128, 54, ['maxima', 'program'], 'dash'),
    arrow('pr', [[900, 234], [900, 246]]),
    arrow('pr', [[770, 190], [800, 190], [800, 71], [832, 71]]), arrow('pr', [[800, 139], [832, 139]]), arrow('pr', [[800, 190], [800, 207], [832, 207]]),
  ].join(''));

  return { overview, solve, processes };
})();
if (typeof module !== 'undefined') module.exports = Arch;
