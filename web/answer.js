'use strict';
// Compares a typed answer with the solver's, by numbers: both are worked out at the same random places. Nothing is sent anywhere.
const Answer = (() => {
  const FN = { sin: Math.sin, cos: Math.cos, tan: Math.tan, sec: x => 1 / Math.cos(x), csc: x => 1 / Math.sin(x), cot: x => 1 / Math.tan(x), asin: Math.asin, acos: Math.acos, atan: Math.atan, arcsin: Math.asin, arccos: Math.acos, arctan: Math.atan,
    sinh: Math.sinh, cosh: Math.cosh, tanh: Math.tanh, asinh: Math.asinh, acosh: Math.acosh, atanh: Math.atanh, exp: Math.exp, log: Math.log, ln: Math.log, sqrt: Math.sqrt, abs: Math.abs, Abs: Math.abs };
  const CONST = { pi: Math.PI, Pi: Math.PI, PI: Math.PI, e: Math.E, E: Math.E };
  // A typed text as a list of functions of the letters, one for each component
  function read(text, letters) {
    const t = text.replace(/[−–]/g, '-').replace(/[·×]/g, '*').replace(/π/g, ' pi ').replace(/θ/g, ' theta ').replace(/[φϕ]/g, ' phi ').replace(/√/g, ' sqrt ').replace(/²/g, '^2').replace(/³/g, '^3').replace(/\*\*/g, '^').replace(/\\/g, '');
    const T = t.match(/\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+|[A-Za-z]+|\S/g) || []; let i = 0;
    const bad = w => { throw Error(w) }, known = w => w in FN || w in CONST || letters.includes(w);
    for (let k = 0; k < T.length; k++) if (/^[A-Za-z]+$/.test(T[k]) && !known(T[k])) { const c = [...T[k]]; if (c.length < 2 || !c.every(known)) bad(`"${T[k]}" has no meaning here`); T.splice(k, 1, ...c); k += c.length - 1 }
    const take = c => { if (T[i] !== c) bad(i < T.length ? `"${c}" was expected before "${T[i]}"` : `"${c}" is missing at the end`); i++ };
    const sum = () => { let a = product(); while (T[i] === '+' || T[i] === '-') { const s = T[i++] === '+' ? 1 : -1, l = a, r = product(); a = v => l(v) + s * r(v) } return a };
    const starts = c => c !== undefined && /^[\w.(]/.test(c);
    const product = () => { let a = sign(); for (;;) { const c = T[i]; if (c === '*' || c === '/') { i++; const l = a, r = sign(); a = c === '*' ? v => l(v) * r(v) : v => l(v) / r(v) } else if (starts(c)) { const l = a, r = power(); a = v => l(v) * r(v) } else return a } };
    const sign = () => { if (T[i] === '-') { i++; const a = sign(); return v => -a(v) } if (T[i] === '+') { i++; return sign() } return power() };
    const power = () => { const a = one(); if (T[i] !== '^') return a; i++; const b = sign(); return v => Math.pow(a(v), b(v)) };
    const one = () => {
      const c = T[i++]; if (c === undefined) bad('the end is missing');
      if (c === '(') { const a = sum(); take(')'); return a }
      if (/^[\d.]/.test(c)) { const n = Number(c); if (isNaN(n)) bad(`"${c}" cannot be read`); return () => n }
      if (c in FN && !letters.includes(c)) {
        const f = FN[c]; let p = null; if (T[i] === '^') { i++; p = one() }
        let a; if (T[i] === '(') { i++; a = sum(); take(')') } else bad(`write ${c}(…), with brackets`);
        return p ? v => Math.pow(f(a(v)), p(v)) : v => f(a(v));
      }
      if (letters.includes(c)) return v => v[c];
      if (c in CONST) return () => CONST[c];
      bad(`"${c}" cannot be read here`);
    };
    if (!T.length) bad('type an answer first');
    // a list: [a, b] or (a, b)
    const list = () => { const open = T[i], end = { '[': ']', '(': ')' }[open], k = i; if (!end) return null; let d = 0, comma = false; for (let j = i; j < T.length; j++) { if ('(['.includes(T[j])) d++; if (')]'.includes(T[j]) && !--d) { if (j < T.length - 1) return null; break } if (T[j] === ',' && d === 1) comma = true } if (!comma && open === '(') return null;
      i++; const L = [sum()]; while (T[i] === ',') { i++; L.push(sum()) } take(end); if (k) bad('cannot read this'); return L };
    const out = list() || [sum()]; if (i < T.length) bad(`"${T[i]}" was not expected`); return out;
  }
  const places = letters => { let s = 7; const r = () => (s = (s * 16807) % 2147483647) / 2147483647; return Array.from({ length: 12 }, () => Object.fromEntries(letters.map(l => [l, /^[nkm]$/.test(l) ? 1 + Math.floor(9 * r()) : .25 + 1.4 * r()]))) };
  // {ok, say}. letters: what the problem may contain, n, k and m being whole numbers; free: an added constant does not matter (potentials)
  function check(typed, right, letters = [], free = false) {
    let A, B = read(right, letters);
    try { A = read(typed, letters) } catch (e) { return { ok: null, say: 'Not read: ' + e.message + '.' } }
    if (A.length !== B.length) return { ok: null, say: B.length > 1 ? `The answer has ${B.length} components: write [a, b${B.length > 2 ? ', c' : ''}].` : 'The answer is one expression, not a list.' };
    let close = true, same = true, met = 0; const first = {};
    for (const v of places(letters)) for (let k = 0; k < B.length; k++) {
      let a = A[k](v), b = B[k](v); if (!isFinite(b)) continue;
      if (!isFinite(a)) return { ok: false, say: 'Not right: this has no value at some places where the answer has one.' };
      if (free) { if (!(k in first)) { first[k] = a - b; continue } a -= first[k] }
      const d = Math.abs(a - b), m = Math.max(Math.abs(b), 1e-3 * (1 + Math.abs(a))); met++; if (d > 1e-8 * (m + 1)) same = false; if (d > 2e-3 * m) close = false;
    }
    const [p, q] = places(letters), varies = L => L.some(f => Math.abs(f(p) - f(q)) > 1e-12 * (1 + Math.abs(f(p))));
    if (met < 3) return { ok: null, say: 'This could not be compared. Look at the answer instead.' };
    // Only a decimal can be a rounded answer; a plain one must be right up to its last digit
    const plain = /^\s*[-−]?\d*\.(\d+)\s*$/.exec(typed), rounded = /\d\.|\.\d/.test(typed) && (!plain || Math.abs(A[0](p) - B[0](p)) <= 1.001 * 10 ** -plain[1].length);
    return same ? { ok: true, say: 'Right.' } : close && rounded && !varies(A) && !varies(B) ? { ok: true, say: 'Right to the digits given. Look at the answer for the exact value.' } : { ok: false, say: 'Not right yet.' };
  }
  return { check };
})();
if (typeof module !== 'undefined') module.exports = Answer;
