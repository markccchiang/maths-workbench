"""Does a series converge?

    converges((-1)^k/sqrt(k), k, 1, oo)      absolutely, conditionally or not at all, and by which test
    converges(x^k/k, k, 1, oo, x)            the real x for which the power series converges

The answer is checked by the size of the terms far out, which does not use any of the tests (see measure in gr/convergence.py)."""
import random
import re

import mpmath as mp
import sympy as sp

from .. import plain, series
from ..clock import TimeUp, limit
from ..convergence import ABS, COND, DIV, WORDS, Open, brackets, decide, region, measure
from ..worked import L, node
from ..latex import Bad
from ..problem import Problem, ProblemType, Verdict, register
from ..reader import is_latex, split_conditions
from .integral import FAIL, _commas, tex

NAMES = r'converges|converge|convergence|radius'
USE = 'please type converges(term, k, 1, oo), or converges(term, k, 1, oo, x) for a power series in x'


def read(t):
    body, words = split_conditions(t)
    if is_latex(body):
        return None
    m = re.match(r'\s*(%s)\s*\((.*)\)\s*$' % NAMES, body, re.S | re.I)
    if not m:
        return None
    P = [q.strip() for q in _commas(m[2])]
    inner = re.match(r'(?:sum|Sum)\s*\((.*)\)$', P[0], re.S)
    if inner:                                                # converges(sum(1/k^2, k, 1, oo))
        P = [q.strip() for q in _commas(inner[1])] + P[1:]
    if len(P) not in (4, 5):
        raise Bad(USE)
    plain.DIVISORS.clear()
    a, k, lo, hi = (plain.read(q) for q in P[:4])
    x = plain.read(P[4]) if len(P) == 5 else None
    if not k.is_Symbol or x is not None and (not x.is_Symbol or x == k):
        raise Bad(USE)
    if hi != sp.oo or not lo.is_Integer:
        raise Bad('the sum must go from a whole number to infinity: a finite sum always has a value')
    if words:
        raise Bad('no conditions are used here; give a letter a number, as in  for p=2')
    own = a.free_symbols - {k, x}
    if x is None and len(own) == 1:
        s = own.pop()
        raise Bad('for a power series in %s add it at the end: converges(%s, %s, %s, oo, %s). Otherwise give %s a number, as in  for %s=2' % (s, P[0], P[1], P[2], s, s, s))
    if own:
        raise Bad('please give the letters numbers, as in  for %s=2' % sorted(own, key=str)[0])
    if x is not None and not a.has(x):
        raise Bad('the term does not contain %s' % x)
    for g in plain.divisors([k], []):
        j = next((j for j in range(int(lo), int(lo) + 60) if g.subs(k, j) == 0), None)
        if j is not None:
            raise Bad('the term has no value at %s = %s, where it divides by zero' % (k, j))
    K = sp.Symbol(k.name, integer=True)
    S = {k: K, **({x: sp.Symbol(x.name, real=True)} if x is not None else {})}
    a = a.subs(S, simultaneous=True)
    if x is None:
        for j in range(int(lo), int(lo) + 5):
            if a.subs(K, j).has(sp.zoo, sp.nan, sp.oo):
                raise Bad('the term has no value at %s = %s' % (k, j))
    return Problem('converges', t, dict(f=a, k=K, a=lo, x=S.get(x)))


def show(p):
    d = p.data
    return r'\sum_{%s=%s}^{\infty} %s' % (sp.latex(d['k']), sp.latex(d['a']), tex(d['f']))


FIRST = 6     # the first terms looked at for an x where one has no value


def gaps(d):
    """[(x0, j)]: the real x0 where the term for k = j, one of the first few, has no value (x^(-1) at x = 0)."""
    out = {}
    x, k = d['x'], d['k']
    for j in range(int(d['a']), int(d['a']) + FIRST):
        t = d['f'].subs(k, j)
        den = sp.denom(sp.together(sp.powsimp(t, force=True)))
        try:
            roots = sp.solve(den, x) if den.has(x) else []
        except NotImplementedError:
            continue
        for z in roots:
            if z.is_real and z not in out and t.subs(x, z).has(sp.zoo, sp.nan, sp.oo, -sp.oo):
                out[z] = j
    return sorted(out.items(), key=lambda q: float(q[0]))


def without(I, d):
    """The set I without the x where a first term has no value, and those x with their k."""
    holes = [(z, j) for z, j in gaps(d) if I.contains(z) == True]
    return (sp.Complement(I, sp.FiniteSet(*[z for z, _ in holes])) if holes else I), holes


def find(p):
    d = p.data
    try:
        if d['x'] is None:
            return sp.Symbol(decide(d['f'], d['k'])[0])
        return without(region(d['f'], d['k'], d['x'])[0], d)[0]
    except Open:
        return None


def steps(p, a):
    d = p.data
    if d['x'] is None:
        v, ns = decide(d['f'], d['k'])
        return ns if sp.Symbol(v) == a.value else []
    I, ns, _, _ = region(d['f'], d['k'], d['x'])
    J, holes = without(I, d)
    if J != a.value:
        return []
    if holes:
        x, k = d['x'], d['k']
        ns = ns + [node('But the term for $%s = %s$ is $%s$, which has no value at $%s = %s$. So the series converges for $%s \\in %s$' % (
            L(k), j, L(d['f'].subs(k, j)), L(x), L(z), L(x), brackets(J))) for z, j in holes[:1]]
    return ns


class Checker:
    def __init__(self, p, seed=7, seconds=20):
        self.p, self.seconds = p, seconds
        self.rng = random.Random(seed)
        self.done, self.trouble, self.divergent = [], [], 0
        self.total = None

    def prepare(self, n=3):
        return []

    def places(self, I):
        """Values of x at the ends of the answer, close to them on both sides, and far away; and where a first term has no value."""
        holes = [z for z, _ in gaps(self.p.data)]
        if isinstance(I, (sp.Union, sp.Complement)):
            parts = I.args if isinstance(I, sp.Union) else [I.args[0]]
            return holes + [q for J in parts for q in self.places(J) if q not in holes]
        return holes + self._places(I)

    def _places(self, I):
        R = lambda lo, hi: sp.Rational(self.rng.randint(lo, hi), 1000)
        if I == sp.EmptySet:
            return [sp.Integer(0), sp.Integer(1), sp.Integer(-1), sp.Integer(1000), sp.Integer(-1000)] + [R(-9000, 9000) for _ in range(3)]
        if isinstance(I, sp.FiniteSet):
            c = I.args[0]
            return [c, c + sp.Rational(1, 1000), c - sp.Rational(1, 1000), c + 1]
        if I == sp.Reals:
            return [R(-9000, 9000) for _ in range(4)] + [sp.Integer(1000), sp.Integer(-1000)]
        if I.start == -sp.oo or I.end == sp.oo:                  # (1, oo): near the end, a little further, and far out
            ends = [(e, s) for e, s in ((I.start, 1), (I.end, -1)) if e.is_finite]
            out = [e for e, _ in ends] + [e + s * q for e, s in ends for q in (sp.Rational(1, 10), -sp.Rational(1, 10), 2)]
            return out + [sp.Integer(1000) if I.end == sp.oo else sp.Integer(-1000)] + ([sp.Integer(-1000)] if I.start == -sp.oo and I.end == sp.oo else [])
        r, h = I.end - I.start, sp.Rational(1, 500)
        return [I.start, I.end, I.start + h * r, I.end - h * r, I.start - h * r, I.end + h * r, I.start + r * sp.Rational(self.rng.randint(200, 800), 1000), I.end + 3 * r, I.start - 2 * r]

    def check(self, ans, quick=False):
        d = self.p.data
        try:
            with limit(self.seconds):
                if d['x'] is None:
                    m = measure(d['f'], d['k'])
                    if m is None:
                        return Verdict('no', 'the sizes of the terms do not tell whether the sum converges')
                    if m != str(ans.value):
                        return Verdict('wrong', 'by the size of its terms the sum %s' % WORDS[m])
                    return Verdict('yes')
                holes = [z for z, _ in gaps(d)]
                for q in self.places(ans.value):
                    if q in holes:                           # a first term has no value there: neither has the series
                        if ans.value.contains(q):
                            return Verdict('wrong', 'at %s = %s one of the first terms has no value' % (d['x'], q))
                        continue
                    f = d['f'].subs(d['x'], q)
                    m = ABS if f == 0 else measure(f, d['k'])
                    if m is None:
                        return Verdict('no', 'the sizes of the terms do not tell whether the series converges at %s = %s' % (d['x'], q))
                    if (m != DIV) != bool(ans.value.contains(q)):
                        return Verdict('wrong', 'by the size of its terms the series %s at %s = %s' % (WORDS[m], d['x'], q))
                return Verdict('yes')
        except TimeUp:
            return Verdict('no', 'the check took too long')
        except FAIL + (TypeError,) as e:
            return Verdict('no', 'the check could not be made: %s' % e)

    def confirm(self, v, seconds=8):
        """The sum added up by the solver's routine for sums, which has a test of its own."""
        d = self.p.data
        if d['x'] is not None:
            return v
        try:
            with limit(seconds):
                y, _ = series.total(d['f'], d['k'], d['a'], sp.oo)
            self.total, has = y, True
        except series.Diverges:
            has = False
        except (TimeUp, series.Unsure) + FAIL:
            return v
        m = measure(d['f'], d['k'])
        if has != (m != DIV):
            v.level, v.reason = 'no', 'the two numerical checks disagree'
        else:
            v.level, v.second = 'twice', 'adding the sum up' if has else 'the test built into the routine that adds sums up'
        return v


def describe(p, a, v):
    d = p.data
    out = dict(noun='test', found='Decided', columns=['', ''])
    if a is None or not v or v.level not in ('yes', 'twice', 'partial'):
        return out
    K = sp.latex(d['k'])
    if d['x'] is None:
        w = str(a.value)
        out['statement'] = r'%s\quad\text{%s}' % (show(p), WORDS[w])
        out['text'], out['tex'] = WORDS[w], r'\text{%s}' % WORDS[w]
        if w == COND:
            out['more'] = [r'The sum converges, but $\sum |a_{%s}|$ diverges: the terms must be added in this order.' % K]
        if v.level == 'twice' and w != DIV:
            y = total(p)
            if y is not None:
                out['more'] = out.get('more', []) + ['Its value is about $%s$.' % re.sub(r'\.0$', '', mp.nstr(y, 10))]
    else:
        x, I = sp.latex(d['x']), a.value
        _, _, r, c = region(d['f'], d['k'], d['x'])
        out['statement'] = r'%s\quad\text{converges for}\quad %s \in %s' % (show(p), x, brackets(I))
        out['text'], out['tex'] = brackets(I, False), brackets(I)
        if r is not None:                                     # a power series in x - c
            out['radius'] = str(r)
            out['more'] = [r'Radius of convergence: $R = %s$, about the centre $%s = %s$.' % (sp.latex(r), x, sp.latex(c))]
    out['check'] = 'The size of the terms was measured far out, at %s from e^20 to e^160, and neighbouring terms were added to see whether they cancel%s.' % (
        d['k'], '' if d['x'] is None else ': at both ends, close to them on both sides, and further away') + (' Confirmed by %s.' % v.second if v.level == 'twice' and v.second else '') + \
        ' That is strong evidence; the steps give the proof.'
    return out


def total(p):
    d = p.data
    try:
        with limit(6):
            return mp.re(series.total(d['f'], d['k'], d['a'], sp.oo)[0])
    except Exception:
        return None


TYPE = register(ProblemType('converges', read, show, Checker, ['closed']))
