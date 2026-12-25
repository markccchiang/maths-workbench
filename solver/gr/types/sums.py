"""Sums, finite and infinite: read, shown and checked against the sum added up numerically."""
import itertools
import random
import re

import mpmath as mp
import sympy as sp

from .. import latex, plain, series
from ..clock import TimeUp, limit
from ..latex import Bad
from ..numeric import CannotEvaluate, cond, value
from ..problem import Problem, ProblemType, Verdict, register
from ..reader import is_latex, settle, split_conditions
from ..sample import aimed, rounds, spanned, spread_values, values
from .integral import FAIL, _commas, _conditions, _num, tex

NEEDED = 3
ERR = FAIL + (series.Unsure,)


def read(t):
    body, words = split_conditions(t)
    if is_latex(body):
        if '\\sum' not in body:
            return None
        e = plain.given(latex.read(body.rstrip(' .,=')))
        S = list(e.atoms(sp.Sum))
        if len(S) != 1 or e != S[0] and not (e / S[0]).is_number:
            raise Bad('please type one sum, such as \\sum_{k=1}^{\\infty} \\frac{1}{k^2}')
        c, s = sp.simplify(e / S[0]), S[0]
        k, a, b = s.limits[0]
        f = c * s.function
    else:
        m = re.match(r'\s*(?:sum|Sum|∑|summation)\s*\((.*)\)\s*$', body, re.S)
        if not m:
            return None
        P = _commas(m[1])
        if len(P) == 2 and P[1].strip().startswith('('):              # sum(f, (k, a, b))
            P = [P[0]] + _commas(P[1].strip()[1:-1])
        if len(P) == 3 and '=' in P[1]:                               # sum(f, k=1, oo)
            P = [P[0]] + P[1].split('=') + [P[2]]
        if len(P) == 2 and '=' in P[1] and '..' in P[1]:              # sum(f, k=1..oo)
            P = [P[0]] + re.split(r'=|\.\.', P[1])
        if len(P) != 4:
            raise Bad('please type a sum as sum(f, k, from, to)')
        plain.DIVISORS.clear()
        f, k, a, b = (plain.read(p) for p in P)
        if k.is_Symbol and a.is_Integer:                         # k/k is 1 at once, but the term for k = 0 has no value
            for g in plain.divisors([k], []):
                top = int(b) if b.is_Integer else int(a) + 60 if b == sp.oo else int(a)
                hit = next((j for j in range(int(a), min(top, int(a) + 60) + 1) if g.subs(k, j) == 0), None)
                if hit is not None:
                    raise Bad('the term has no value at %s = %s, where it divides by zero' % (k, hit))
    if not k.is_Symbol:
        raise Bad('the index of a sum must be a letter')
    if k in sp.sympify(a).free_symbols | sp.sympify(b).free_symbols:
        raise Bad('the limits contain the index of the sum')
    if a == sp.oo or b == -sp.oo or a == -sp.oo and b != sp.oo:
        raise Bad('sums must go up from a number to a number or infinity, or from minus infinity to infinity')
    f = f.xreplace({s: sp.harmonic(sp.Symbol(s.name[2:])) for s in f.free_symbols if re.fullmatch('H_[a-z]', s.name)})      # H_k
    cs, whole = _conditions(words)
    return make(f, k, a, b, cs, whole, t)


def make(f, k, a, b, cs=(), whole=(), text=''):
    f, a, b = map(sp.sympify, (f, a, b))
    new, assumed, ints = settle([f, a, b] + [c.lhs + c.rhs for c in cs], list(cs), set(whole), k)
    K = sp.Symbol(k.name, integer=True)
    S = {**new, k: K}
    f = f.subs(S, simultaneous=True)
    cs = [type(c)(c.lhs.xreplace(S), c.rhs.xreplace(S), evaluate=False) for c in cs]
    a, b = a.xreplace(S), b.xreplace(S)
    for e in (a, b):
        if e not in (sp.oo, -sp.oo) and e.is_integer is False:
            raise Bad('the limits of a sum must be whole numbers')
    return Problem('sum', text, dict(f=f, x=K, a=a, b=b), [new[s] for s in sorted(new, key=str)], cs, assumed)


def show(p):
    d = p.data
    return r'\sum_{%s=%s}^{%s} %s' % (sp.latex(d['x']), sp.latex(d['a']), sp.latex(d['b']), tex(d['f']))


class Checker:
    """Compares answers with the sum added up numerically at sample values of the letters."""

    def __init__(self, p, seed=7, seconds=12):
        self.p, self.seconds = p, seconds
        self.rng = random.Random(seed)
        self.conds = p.conditions + p.assumed
        self.ints = {s for s in p.letters if s.is_integer}
        self.done = []
        self.trouble = []
        self.divergent = 0

    def calculate(self, v, seconds=None):
        for w, y, e in self.done:
            if w == v:
                return y, e
        d = self.p.data
        y = e = None
        try:
            with limit(seconds or self.seconds):
                y, e = series.total(d['f'], d['x'], d['a'], d['b'], _num(v))
        except series.Diverges as z:
            self.divergent += 1
            self.trouble.append('diverges: %s' % z)
        except TimeUp:
            self.trouble.append('adding up the sum took too long')
        except ERR as z:
            self.trouble.append(str(z) or type(z).__name__)
        self.done.append((v, y, e))
        return y, e

    def meets(self, v, conds):
        try:
            return all(cond(c)(_num(v)) for c in conds)
        except (CannotEvaluate,) + FAIL:
            return False

    def draw(self, extra=()):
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
        for i in range(12):
            v = spread_values(self.p.letters, self.conds + list(extra), self.rng, self.ints, i)
            if v is None:
                return
            yield v

    def prepare(self, n=NEEDED):
        for v in self.draw():
            self.calculate(v)
            if sum(y is not None for _, y, _ in self.done) >= (n if self.p.letters else 1):
                break
        return [(v, y) for v, y, _ in self.done if y is not None]

    def check(self, ans, quick=False):
        good, seen = [], []
        need = 1 if quick else NEEDED if self.p.letters else 1
        more = lambda: [] if quick else itertools.chain(
            aimed(self.p.letters, self.conds + list(ans.conditions), self.rng, self.ints, good,
                  [v for v, y, _ in self.done if y is not None and self.meets(v, ans.conditions)]),
            spanned(self.p.letters, self.conds + list(ans.conditions), self.rng, self.ints, good))
        for v, late in rounds(self.draw(ans.conditions), good, need, more):
            if v in seen:
                continue
            seen.append(v)
            y, e = self.calculate(v, 2 if late else None)
            if y is None:
                continue
            try:
                with mp.workdps(series.DPS), limit(6):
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
            if abs(y - r) > max(mp.mpf('1e-12'), 30 * abs(e) / max(abs(y), mp.mpf('1e-30'))) * max(abs(y), mp.mpf('1e-12')):
                return Verdict('wrong', 'the numbers differ', good + [(v, y, r)])
            good.append((v, y, r))
        if len(good) < need:
            return Verdict('no', (self.trouble or ['too few test values'])[-1], good)
        return Verdict('yes', '', good)

    def confirm(self, verdict, seconds=6):
        d = self.p.data
        for v, y, r in verdict.samples[:2]:
            try:
                with limit(seconds):
                    z = series.again(d['f'], d['x'], d['a'], d['b'], _num(v))
            except (TimeUp,) + ERR + (series.Diverges,):
                continue
            if z is None:
                continue
            if abs(z - r) <= mp.mpf('1e-12') * max(abs(r), mp.mpf('1e-12')):
                verdict.level, verdict.second = 'twice', 'a second summation method'
            else:
                verdict.level, verdict.reason = 'no', 'the two numerical checks disagree'
            return verdict
        return verdict


TYPE = register(ProblemType('sum', read, show, Checker, ['closed', 'sympy', 'maxima']))
