"""Definite integrals: how they are read, shown and checked."""
import itertools
import random
import re
import time

import mpmath as mp
import sympy as sp
from mpmath.libmp import NoConvergence

from .. import latex, maxima, plain, quad, second
from ..clock import TimeUp, limit
from ..latex import Bad
from ..numeric import CannotEvaluate, cond, value
from ..problem import Problem, ProblemType, Verdict, register
from ..reader import is_latex, settle, split_conditions
from ..sample import aimed, rounds, spanned, spread_values, values

NEEDED = 3                                     # agreeing samples wanted when the problem has letters
FAIL = (CannotEvaluate, ValueError, TypeError, ZeroDivisionError, OverflowError, NoConvergence, NotImplementedError,
        IndexError, AttributeError, SystemError)


def read(t):
    body, words = split_conditions(t)
    from .multiple import read as several
    from .region import read as region
    p = region(body, words, t, _commas, _conditions, is_latex(body)) or several(body, words, t, _commas, _conditions, is_latex(body))
    if p is not None:
        return p
    if is_latex(body):
        if '\\int' not in body:
            return None
        tail = re.search(r'(\\[;,! ]|\\q?quad|\s|,)*(\[[^\[\]]*(?:[<>]|\\(?:le|ge)q?(?![a-z]))[^\[\]]*\])\s*$', body)
        if tail:
            body, words = body[:tail.start()], words or tail[2]
        f, x, a, b, c = latex.integral(body.rstrip(' .,='))
        f, a, b, c = (plain.given(e) if isinstance(e, sp.Basic) else e for e in (f, a, b, c))
        f = c * f
        if a is None:
            return _indefinite(f, x, words, t)
    else:
        m = re.match(r'\s*(?:int|integrate|integral)\s*\((.*)\)\s*$', body, re.S | re.I)
        if m:
            P = _commas(m[1])
            if len(P) == 2 and P[1].strip().startswith('('):              # integrate(f, (x, a, b))
                P = [P[0]] + _commas(P[1].strip()[1:-1])
            if len(P) == 2 and '=' not in P[1] and '..' not in P[1]:
                return _indefinite(plain.read(P[0]), plain.read(P[1]), words, t)
            if len(P) == 3 and '=' not in P[1]:
                raise Bad('please give both limits: int(f, x, from, to), or none: int(f, x)')
            if len(P) == 3 and '=' in P[1]:
                v, lo = P[1].split('=')
                P = [P[0], v, lo, P[2]]
            if len(P) == 2 and '..' in P[1]:
                P = [P[0]] + re.split(r'=|\.\.', P[1])
            if len(P) != 4:
                raise Bad('please type an integral as int(f, x, from, to)')
            f, x, a, b = (plain.read(p) for p in P)
        else:
            m = None if not re.match(r'\s*(?:∫|int(?:egral)?(?![A-Za-z]))\s*_|.*\bto\b', body, re.S) else re.match(r'\s*(?:∫|int(?:egral)?(?![A-Za-z]))\s*_?\s*(.+?)\s*(?:\^|\bto\b)\s*(\S+)\s+(.*?)\s*\bd\s*([A-Za-zα-ω]+)\s*$', body, re.S)
            if not m:
                m = re.match(r'\s*(?:∫|int(?:egral)?\b)\s*(.*?)\s*\bd\s*([A-Za-zα-ω]+)\s*$', body, re.S)
                if not m:
                    return None
                return _indefinite(plain.read(m[1]), plain.read(m[2]), words, t)
            a, b, f, x = plain.read(m[1].strip('()') if '(' not in m[1][1:] else m[1]), plain.read(m[2]), plain.read(m[3]), plain.read(m[4])
    if not x.is_Symbol:
        raise Bad('the variable of integration must be a letter')
    if x in a.free_symbols | b.free_symbols:
        raise Bad('the limits contain the variable of integration')
    cs, whole = _conditions(words)
    return make(f, x, a, b, cs, whole, t)


def _indefinite(f, x, words, t):
    from .antiderivative import make as indefinite
    if not x.is_Symbol:
        raise Bad('the variable of integration must be a letter')
    cs, whole = _conditions(words)
    return indefinite(f, x, cs, whole, t)


def _conditions(words):
    if words and ('\\' in words or words.startswith('[')):
        cs, full = latex.conditions(words)
        if not full:
            raise Bad('cannot read the conditions %s' % words)
        return cs, set()
    return plain.relations(words)


def _commas(t):
    out, d, cur = [], 0, ''
    for c in t:
        d += (c in '([{') - (c in ')]}')
        if c == ',' and d == 0:
            out.append(cur)
            cur = ''
        else:
            cur += c
    return out + [cur]


def make(f, x, a, b, cs=(), whole=(), text=''):
    f, a, b = map(sp.sympify, (f, a, b))
    new, assumed, ints = settle([f, a, b] + [c.lhs + c.rhs for c in cs], list(cs), set(whole), x)
    X = sp.Symbol('x_' if any(s.name == 'x' for s in new) else 'x', real=True) if x.name == 'x' else sp.Symbol(x.name, real=True)
    S = {**new, x: X}
    f = f.subs(S, simultaneous=True) if not f.has(sp.Sum, sp.Product) else f.xreplace(S)
    if f.has(sp.zoo, sp.nan):
        raise Bad('the integrand is undefined')
    cs = [type(c)(c.lhs.xreplace(S), c.rhs.xreplace(S), evaluate=False) for c in cs]
    a, b = a.xreplace(S), b.xreplace(S)
    return Problem('integral', text, dict(f=f, x=X, a=a, b=b), [new[k] for k in sorted(new, key=str)], cs, assumed)


def show(p):
    d = p.data
    return r'\int_{%s}^{%s} %s\,\mathrm{d}%s' % (sp.latex(d['a']), sp.latex(d['b']), tex(d['f']), sp.latex(d['x']))


def tex(e):
    s = sp.latex(e, ln_notation=True, inv_trig_style='full')
    return r'\left(%s\right)' % s if e.is_Add else s


class Checker:
    """Compares answers with the integral itself, calculated numerically at sample values of the letters."""

    def __init__(self, p, seed=7, seconds=12):
        self.p, self.seconds = p, seconds
        self.rng = random.Random(seed)
        self.conds = p.conditions + p.assumed
        self.ints = {s for s in p.letters if s.is_integer}
        self.done = []                          # [(values, calculated, relative error)]
        self.trouble = []
        self.divergent = 0
        self.again = {}                         # (rule, sample) -> the second calculation, kept for the next answer

    def calculate(self, v, seconds=None):
        for w, y, e in self.done:
            if w == v:
                return y, e
        d = self.p.data
        try:
            with limit(seconds or self.seconds):
                y, e = quad.integrate(d['f'], d['x'], d['a'], d['b'], v)
        except quad.Diverges as z:
            self.divergent += 1
            self.trouble.append('diverges: %s' % z)
            y = e = None
        except TimeUp:
            self.trouble.append('the numerical calculation took too long')
            y = e = None
        except (quad.Unsure,) + FAIL as z:
            self.trouble.append(str(z) or type(z).__name__)
            y = e = None
        self.done.append((v, y, e))
        return y, e

    def meets(self, v, conds):
        try:
            return all(cond(c)(_num(v)) for c in conds)
        except (CannotEvaluate,) + FAIL:
            return False

    def draw(self, extra=()):
        """Sample values: first those already calculated, then new ones."""
        tests = []
        for c in extra:
            try:
                tests.append(cond(c))
            except CannotEvaluate:
                pass
        for v, y, _ in list(self.done):
            try:
                if y is not None and all(t(_num(v)) for t in tests):
                    yield v
            except FAIL:
                continue
        if not self.p.letters:
            if not self.done:
                yield {}
            return
        for i in range(9):
            v = spread_values(self.p.letters, self.conds + list(extra), self.rng, self.ints, i)
            if v is None:
                return
            yield v

    def prepare(self, n=NEEDED):
        """Calculate the integral at a few samples before any answer is known."""
        for v in self.draw():
            self.calculate(v)
            if sum(y is not None for _, y, _ in self.done) >= (n if self.p.letters else 1):
                break
        return [(v, y) for v, y, _ in self.done if y is not None]

    def check(self, ans, quick=False):
        good = []
        need = NEEDED if self.p.letters else 1
        seen = []
        more = lambda: [] if quick else itertools.chain(
            aimed(self.p.letters, self.conds + list(ans.conditions), self.rng, self.ints, good,
                  [v for v, y, _ in self.done if y is not None and self.meets(v, ans.conditions)]),
            spanned(self.p.letters, self.conds + list(ans.conditions), self.rng, self.ints, good))
        for v, late in rounds(self.draw(ans.conditions), good, 1 if quick else need, more):
            if v in seen:
                continue
            seen.append(v)
            y, e = self.calculate(v, 2 if late else None)
            if y is None:
                continue
            try:
                with mp.workdps(quad.DPS), limit(6):
                    r = value(ans.value, _num(v))
            except TimeUp:
                if late:
                    continue
                return Verdict('no', 'the answer could not be calculated in time', good)
            except FAIL as z:
                if late:
                    continue
                return Verdict('no', 'the answer could not be calculated: %s' % z, good)
            if not mp.isfinite(r):
                if self.p.letters:
                    continue
                return Verdict('wrong', 'the answer has no finite value', good)
            if abs(y - r) > max(1e-9, 30 * float(e)) * max(abs(y), 1e-9):
                return Verdict('wrong', 'the numbers differ', good + [(v, y, r)])
            good.append((v, y, r))
        if len(good) < (1 if quick else need):
            return Verdict('no', (self.trouble or ['too few test values'])[-1], good)
        return Verdict('yes', '', good)

    def confirm(self, verdict, seconds=6):
        """Repeat one of the samples with Arb, or with Maxima's numerical rules where Arb cannot go."""
        d = self.p.data
        if d['f'].has(sp.I) and sp.oo in (abs(d['a']), abs(d['b'])) and self.by_maxima(verdict):
            return verdict                              # a complex wave out to infinity, as in a Fourier transform: Arb gives up after a second a sample
        for v, y, r in verdict.samples[:2]:
            z = self.kept('arb', v, lambda: second.integrate(d['f'], d['x'], d['a'], d['b'], v), seconds, Exception)
            if z is None:                                # Arb can also fail inside its own code when time runs out
                continue
            if abs(z - r) <= 1e-9 * max(abs(r), 1e-9):
                verdict.level, verdict.second = 'twice', 'Arb'
            else:
                verdict.level, verdict.reason = 'no', 'the two numerical checks disagree'
            return verdict
        self.by_maxima(verdict)
        return verdict

    def by_maxima(self, verdict):
        """Maxima's numerical rules on one of the samples; True when they agree."""
        d = self.p.data
        for v, y, r in verdict.samples[:2]:
            got = self.kept('maxima', v, lambda: maxima.number(d['f'], d['x'], d['a'], d['b'], v), None, (maxima.NoAnswer,) + FAIL, 4)
            if got is None:
                continue
            z, e = got
            if e < 1e-7 * abs(r) and abs(z - r) <= 1e-8 * abs(r):     # a mismatch here proves nothing: this rule gives no guarantee
                verdict.level, verdict.second = 'twice', 'Maxima'
                return True
        return False

    def kept(self, rule, v, run, seconds, errors, slow=None):
        """run(), under a time limit if seconds, or None when it fails. A result, or a failure that came quickly (in under
        slow seconds, half the limit by default), is kept for the later answers at the same sample; a failure that may be
        the clock's is not, so they try again."""
        key = (rule, tuple(sorted(v.items(), key=lambda q: str(q[0]))))
        if key in self.again:
            return self.again[key]
        t = time.monotonic()
        try:
            if seconds:
                with limit(seconds):
                    got = run()
            else:
                got = run()
        except TimeUp:
            return None
        except errors:
            if time.monotonic() - t > (slow or seconds / 2):
                return None
            got = None
        self.again[key] = got
        return got


def _num(v):
    return {k: mp.mpf(int(z.p)) / int(z.q) if isinstance(z, sp.Rational) else mp.mpmathify(z) for k, z in v.items()}


TYPE = register(ProblemType('integral', read, show, Checker, ['closed', 'sympy', 'maxima']))
