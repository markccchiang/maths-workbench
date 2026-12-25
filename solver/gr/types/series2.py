"""Series of a function of two variables (gr/series2.py):

    powerseries(cos(x + 2*y), x, 0, y, 0)       the whole series in powers of x and y, and where it converges
    taylor(exp(x)*sin(y), x, 0, y, 0, 3)         the terms up to degree 3

The check takes the function along lines through the centre, x = a + t X, y = b + t Y for a few directions (X, Y): the
coefficients of t^0 .. t^8 (up to the degree asked) are worked out numerically and compared with those of the answer. For
the whole series it also sums the series at places well inside the region, against the function, and looks at the size
of its terms far out at places well outside."""
import random
import re

import mpmath as mp
import sympy as sp

from .. import plain
from ..clock import TimeUp, limit
from ..latex import Bad
from ..numeric import build
from ..powerseries import Cannot
from ..problem import Problem, ProblemType, Verdict, register
from ..reader import is_latex, settle, split_conditions
from ..sample import values
from ..series2 import expand, polynomial, shown
from .integral import FAIL, _commas, _conditions, _num, tex

K = 8                                                        # coefficients compared for the whole series
LINES = ((1, 0), (0, 1), (1, 1), (1, -1), (2, -1), (-1, 3))
USE = 'please type powerseries(f, x, a, y, b) for the whole series in powers of x - a and y - b, or taylor(f, x, a, y, b, n) for the terms up to degree n'


def read(t):
    body, words = split_conditions(t)
    if is_latex(body):
        return None
    m = re.match(r'\s*(power_?series|powser|taylor|series)\s*\((.*)\)\s*$', body, re.S | re.I)
    if not m:
        return None
    P = _commas(m[2])
    mode = 'taylor' if m[1].lower() in ('taylor', 'series') else 'whole'
    if len(P) != (6 if mode == 'taylor' else 5):
        return None
    f, x, a, y, b = (plain.read(q) for q in P[:5])
    if not (x.is_Symbol and y.is_Symbol) or x == y or any(q.has(x, y, sp.oo) for q in (a, b)):
        raise Bad(USE)
    N = None
    if mode == 'taylor':
        N = plain.read(P[5])
        if not (N.is_Integer and 0 <= N <= 12):
            raise Bad('the degree must be a whole number from 0 to 12')
        N = int(N)
    if not f.has(x, y):
        raise Bad('the function does not contain %s or %s' % (x, y))
    cs, whole = _conditions(words)
    new, assumed, _ = settle([f, a, b] + [c.lhs + c.rhs for c in cs], list(cs), set(whole), x)
    new.pop(y, None)
    X, Y = sp.Symbol(x.name, real=True), sp.Symbol(y.name, real=True)
    S = {**new, x: X, y: Y}
    f, a, b = (e.subs(S, simultaneous=True) for e in (f, a, b))
    fix = [type(c)(c.lhs.xreplace(S), c.rhs.xreplace(S), evaluate=False) for c in cs]
    letters = [new[s] for s in sorted(new, key=str)]
    name = next(q for q in ('n', 'k', 'm', 'j') if q not in {s.name for s in letters + [X, Y]})
    return Problem('series2', t, dict(f=f, x=X, a=a, y=Y, b=b, N=N, mode=mode, n=sp.Symbol(name, integer=True, nonnegative=True)), letters, fix, assumed)


def show(p):
    d = p.data
    about = r'%s = %s,\ %s = %s' % (sp.latex(d['x']), sp.latex(d['a']), sp.latex(d['y']), sp.latex(d['b']))
    if d['mode'] == 'taylor':
        return r'%s \quad\text{up to degree %d about}\quad %s' % (tex(d['f']), d['N'], about)
    return r'%s \quad\text{about}\quad %s' % (tex(d['f']), about)


def work(p):
    d = p.data
    if d['mode'] == 'taylor':
        return polynomial(d['f'], d['x'], d['a'], d['y'], d['b'], d['N'])
    s, c, said = expand(d['f'], d['x'], d['a'], d['y'], d['b'], d['n'])
    return sp.Tuple(s, c), said


def find(p):
    try:
        return work(p)[0]
    except Cannot:
        return None


def steps(p, a):
    try:
        v, said = work(p)
    except Cannot:
        return []
    return said if v == a.value else []


def sums(series):
    return [q for q in sp.Add.make_args(series) if isinstance(q, sp.Sum)]


def on_line(series, d, X0, Y0, k, e):
    """the coefficients of t^0 .. t^k of the answer along x = a + t X0, y = b + t Y0"""
    t = sp.Dummy('t')
    total = sp.Add(*[q for q in sp.Add.make_args(series) if not isinstance(q, sp.Sum)])
    for S in sums(series):
        g, (m, lo, hi) = S.function, S.limits[0]
        total += sp.Add(*[g.subs(m, i) for i in range(int(lo), int(lo) + k + 2)])
    P = sp.expand(total.subs({d['x']: d['a'] + t * X0, d['y']: d['b'] + t * Y0}, simultaneous=True))
    return [mp.re(build(P.coeff(t, j) if j else P.subs(t, 0))(e)) for j in range(k + 1)]


class Checker:
    def __init__(self, p, seed=7, seconds=40):
        self.p, self.seconds = p, seconds
        self.rng = random.Random(seed)
        self.done, self.trouble, self.divergent = [], [], 0

    def prepare(self, n=3):
        return []

    def envs(self, n=2):
        p = self.p
        out = []
        for _ in range(n if p.letters else 1):
            v = values(p.letters, p.conditions + p.assumed, self.rng, whole={s for s in p.letters if s.is_integer}) if p.letters else {}
            if v is None:
                raise ValueError('no values for the letters')
            out.append(v)
        return out

    def along(self, e, X0, Y0, k, method='step'):
        d = self.p.data
        F = build(d['f'])
        a, b = mp.re(build(d['a'])(e)), mp.re(build(d['b'])(e))
        g = lambda t: F({**e, d['x']: a + t * X0, d['y']: b + t * Y0})
        y = mp.taylor(g, 0, k) if method == 'step' else mp.taylor(g, 0, k, method='quad', radius=mp.mpf('0.05'))
        return [mp.re(q) for q in y]

    def check(self, ans, quick=False):
        d = self.p.data
        V = ans.value
        whole = d['mode'] == 'whole'
        if whole and not (isinstance(V, sp.Tuple) and len(V) == 2):
            return Verdict('no', 'the answer is not a series and a region')
        series, cond = (V[0], V[1]) if whole else (V, sp.true)
        k = K if whole else d['N']
        x, y = d['x'], d['y']
        if not whole:
            try:
                t = sp.Dummy('t')
                deg = sp.Poly(sp.expand(series.subs({x: d['a'] + t * 2, y: d['b'] + t * 3}, simultaneous=True)), t).degree()
            except sp.PolynomialError:
                return Verdict('no', 'the answer is not a polynomial')
            if deg > d['N']:
                return Verdict('wrong', 'the answer has terms of degree %d, more than %d' % (deg, d['N']))
        try:
            with limit(self.seconds), mp.workdps(30):
                for v in self.envs():
                    e = _num(v)
                    for X0, Y0 in LINES:
                        want = self.along(e, X0, Y0, k)
                        got = on_line(series, d, X0, Y0, k, e)
                        for j, (p_, q) in enumerate(zip(want, got)):
                            if not mp.isfinite(q) or abs(p_ - q) > mp.mpf('1e-12') * (1 + abs(p_)):
                                return Verdict('wrong', 'along %s = %s + %st, %s = %s + %st the coefficient of t^%d is %s by numerical differentiation, and the answer gives %s' % (
                                    x, d['a'], X0, y, d['b'], Y0, j, mp.nstr(p_, 10), mp.nstr(q, 10)))
                    if whole and not quick:
                        bad = self.region(series, cond.subs(v) if hasattr(cond, 'subs') else cond, v, e)
                        if bad:
                            return bad
            return Verdict('yes')
        except TimeUp:
            return Verdict('no', 'the check took too long')
        except FAIL as z:
            return Verdict('no', 'the series could not be checked: %s' % z)
        finally:
            self.answer = V

    def region(self, series, cond, v, e):
        """the sum at places well inside, and the terms far out at places well outside"""
        d = self.p.data
        x, y = d['x'], d['y']
        a, b = (float(sp.N(q.subs(v))) for q in (d['a'], d['b']))
        holds = lambda X0, Y0: bool(cond.subs({x: sp.Rational(X0).limit_denominator(1000), y: sp.Rational(Y0).limit_denominator(1000)})) if cond not in (sp.true, sp.false) else cond == sp.true
        grid = [(a + i * 0.45 + 0.05, b + j * 0.45 - 0.07) for i in range(-5, 6) for j in range(-5, 6)]
        near = lambda X0, Y0: [(X0 + p, Y0 + q) for p, q in ((0.12, 0), (-0.12, 0), (0, 0.12), (0, -0.12), (0, 0))]
        ins = [z for z in grid if all(holds(*w) for w in near(*z))]
        outs = [z for z in grid if not any(holds(*w) for w in near(*z))]
        F = build(d['f'])
        ins.sort(key=lambda z: abs(z[0] - a) + abs(z[1] - b))
        for X0, Y0 in ins[:4]:
            at = {**e, x: mp.mpf(X0), y: mp.mpf(Y0)}
            want = F(at)
            if not mp.isfinite(want):
                continue
            s = mp.re(build(sp.Add(*[q for q in sp.Add.make_args(series) if not isinstance(q, sp.Sum)]))(at))
            for S in sums(series):
                g, (m, lo, hi) = S.function, S.limits[0]
                G = build(g)
                s += mp.nsum(lambda j: mp.re(G({**at, m: j})), [int(lo), mp.inf])
            if abs(s - want) > mp.mpf('1e-8') * (1 + abs(want)):
                return Verdict('wrong', 'at %s = %s, %s = %s the series sums to %s, and the function is %s' % (x, mp.nstr(X0, 6), y, mp.nstr(Y0, 6), mp.nstr(s, 10), mp.nstr(want, 10)))
        def far(X0, Y0):
            at = {**e, x: mp.mpf(X0), y: mp.mpf(Y0)}
            return sum(abs(build(S.function)({**at, S.limits[0][0]: int(S.limits[0][1]) + 160})) for S in sums(series))
        for X0, Y0 in ins if sums(series) else []:        # nsum sums some divergent series too (by extrapolation): the terms first
            if far(X0, Y0) > mp.mpf('1e-3'):
                return Verdict('wrong', 'at %s = %s, %s = %s, inside the region, the terms far out are not small: %s' % (x, mp.nstr(X0, 6), y, mp.nstr(Y0, 6), mp.nstr(far(X0, Y0), 4)))
        for X0, Y0 in outs if sums(series) else []:
            if far(X0, Y0) < mp.mpf('1e-6'):
                return Verdict('wrong', 'at %s = %s, %s = %s, outside the region, the terms far out are already small: %s' % (x, mp.nstr(X0, 6), y, mp.nstr(Y0, 6), mp.nstr(far(X0, Y0), 4)))
        return None

    def confirm(self, verdict, seconds=12):
        """the coefficients again, by integrals along a small circle"""
        d = self.p.data
        series = self.answer[0] if d['mode'] == 'whole' else self.answer
        k = K if d['mode'] == 'whole' else d['N']
        try:
            with limit(seconds), mp.workdps(30):
                for v in self.envs(1):
                    e = _num(v)
                    for X0, Y0 in LINES[2:4]:
                        want = self.along(e, X0, Y0, k, 'quad')
                        got = on_line(series, d, X0, Y0, k, e)
                        if not all(abs(p_ - q) <= mp.mpf('1e-10') * (1 + abs(p_)) for p_, q in zip(want, got)):
                            verdict.level, verdict.reason = 'no', 'the two numerical checks disagree'
                            return verdict
                verdict.level, verdict.second = 'twice', 'Taylor coefficients computed along a small circle'
        except (TimeUp,) + FAIL:
            pass
        return verdict


def describe(p, a, v):
    d = p.data
    whole = d['mode'] == 'whole'
    out = dict(noun='power series' if whole else 'Taylor polynomial', found='Worked out', columns=['', ''])
    if a is not None and v and v.level in ('yes', 'twice', 'partial'):
        if whole:
            s, c = a.value
            where = r'\text{for every } %s, %s' % (sp.latex(d['x']), sp.latex(d['y'])) if c == sp.true else r'\text{for}\quad %s' % shown(c)
            out['statement'] = r'%s = %s \quad %s' % (tex(d['f']), sp.latex(s), where)
            out['tex'] = r'%s,\quad %s' % (sp.latex(s), where)
            out['text'] = '%s, %s' % (str(s).replace('**', '^'), 'for every %s, %s' % (d['x'], d['y']) if c == sp.true else 'for ' + str(c).replace('**', '^'))
        else:
            out['statement'] = r'%s = %s + \dots' % (tex(d['f']), sp.latex(a.value))
            out['tex'] = sp.latex(a.value)
            out['text'] = str(a.value).replace('**', '^')
    out['check'] = ('The coefficients along %d lines through the centre were compared with Taylor coefficients worked out numerically' % len(LINES)) + (
        ', the sum with the function at places inside the region, and the size of the terms far out at places outside it.' if whole else '.') + (
        ' Checked a second time by %s.' % v.second if v and v.level == 'twice' and v.second else '')
    return out


TYPE = register(ProblemType('series2', read, show, Checker, ['closed']))
