'use strict';
// What this edition says about itself: the open edition. The shared pages (help.js,
// arch.js, solve.js) ask for these texts by name.
const EDITION = {
  name: 'open',
  // help.js
  unconfirmedFrom: 'SymPy, Maxima or one of the solver\'s own methods',
  foundFrom: 'one of the solver\'s own methods, SymPy, or Maxima.',
  citedSteps: '',
  proposers: 'SymPy, Maxima and the solver\'s own methods propose answers;',
  overviewCaption: 'The whole system. Everything runs',
  proposeStep: 'SymPy and Maxima are algebra systems. The solver\'s own methods cover what they often miss, such as integrals of logarithms by the Beta function.',
  engines: { definite: 'own methods, SymPy, Maxima', multiple: 'own methods, SymPy, Maxima', indefinite: 'SymPy, Maxima', sum: 'own methods, SymPy, Maxima',
             transform: 'SymPy, Maxima', ilaplace: 'SymPy, Maxima' },
  webFiles: [['app.js', 'start page and search']],
  ownFiles: [],
  // arch.js: nothing is built before first use
  built: null,
  overviewTitle: 'Overview: the browser talks to a solver server on your own computer, which asks the engines and checks their answers.',
  solveGroup: 'On your computer, nothing sent to the internet',
  engineBox: ['Engines', 'SymPy, Maxima,', 'own methods'],
  engineList: [['SymPy', 'algebra in Python'], ['Maxima', 'a separate algebra system'], ['Exact values', 'Beta function, sums'], ['Rules', 'trial solutions, separating']],
  engineAll: 'SymPy, Maxima and the solver\'s own methods',
  firstOfTeam: 'Own methods',
  // solve.js
  searching: 'Asking SymPy, Maxima and the solver\'s own methods…',
  entriesAs: ' used',
  citeOf: '',                   // entries come only from extra engines that cite where an answer is found (gr/extras/)
  alsoForm: 'Another form was found too',
  citedWorked: 'Another way to reach the cited value, by standard rules, worked out with SymPy. Its result was compared with that value.',
};
if (typeof module !== 'undefined') module.exports = EDITION;
