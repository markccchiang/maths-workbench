"""The whole power series of a function:   powerseries(exp(-x^2), x, 0)     powerseries(log(x), x, 1)

The answer is the series, with its general term, and the x for which it equals the function (gr/powerseries.py). It is
checked by the first coefficients, against Taylor coefficients worked out numerically from the function; by the sum at
places inside the interval, against the function; and by the size of the terms far out, at the ends of the interval, close
to them on both sides and further away, as for converges."""
import random
import re

import mpmath as mp
import sympy as sp

from .. import plain
from ..clock import TimeUp, limit
from ..convergence import DIV, brackets, measure
from ..latex import Bad
from ..numeric import build
from ..powerseries import Cannot, expand
from ..problem import Problem, ProblemType, Verdict, register
from ..reader import is_latex, settle, split_conditions
from ..sample import values
from .integral import FAIL, _commas, _conditions, _num, tex

NAMES = r'power_?series|powser'
USE = 'please type powerseries(f, x, a): the whole Taylor series of f about x = a, as in powerseries(exp(-x^2), x, 0)'
K = 8          # coefficients compared


def read(t):
    body, words = split_conditions(t)
    if is_latex(body):
        return None
    m = re.match(r'\s*(%s)\s*\((.*)\)\s*$' % NAMES, body, re.S | re.I)
    if not m:
        return None
    P = _commas(m[2])
    if len(P) == 5:                                      # powerseries(f, x, a, y, b): two variables (series2.py)
        return None
    if len(P) not in (2, 3):
        raise Bad(USE)
    f, x = read_f(P[0]), plain.read(P[1])
    a = plain.read(P[2]) if len(P) == 3 else sp.Integer(0)
    if not x.is_Symbol or x in a.free_symbols or a.has(sp.oo):
        raise Bad(USE)
    if not f.has(x):
        raise Bad('the function does not contain %s' % x)
    cs, whole = _conditions(words)
    new, assumed, _ = settle([f, a] + [c.lhs + c.rhs for c in cs], list(cs), set(whole), x)
    X = sp.Symbol(x.name, real=True)
    S = {**new, x: X}
    f, a = (e.subs(S, simultaneous=True) for e in (f, a))
    fix = [type(c)(c.lhs.xreplace(S), c.rhs.xreplace(S), evaluate=False) for c in cs]
    letters = [new[s] for s in sorted(new, key=str)]
    name = next(q for q in ('n', 'k', 'm', 'j') if q not in {s.name for s in letters + [X]})
    return Problem('powerseries', t, dict(f=f, x=X, a=a, n=sp.Symbol(name, integer=True, nonnegative=True)), letters, fix, assumed)


def read_f(t):
    """the function, or integrate(h, t, c, x): an integral up to x, whose series is that of h integrated"""
    m = re.match(r'\s*(?:integrate|int|Integral)\s*\((.*)\)\s*$', t, re.S)
    if not m:
        return plain.read(t)
    Q = _commas(m[1])
    if len(Q) != 4:
        raise Bad('please write the integral up to x as integrate(h, t, 0, x)')
    h, s, lo, hi = (plain.read(q) for q in Q)
    if not s.is_Symbol:
        raise Bad('please write the integral up to x as integrate(h, t, 0, x)')
    return sp.Integral(h, (s, lo, hi))


def show(p):
    d = p.data
    return r'%s \quad\text{about}\quad %s = %s' % (tex(d['f']), sp.latex(d['x']), sp.latex(d['a']))


def find(p):
    d = p.data
    try:
        s, I, _ = expand(d['f'], d['x'], d['a'], d['n'])
    except Cannot:
        return None
    return sp.Tuple(s, I)


def steps(p, a):
    d = p.data
    try:
        s, I, said = expand(d['f'], d['x'], d['a'], d['n'])
    except Cannot:
        return []
    return said if sp.Tuple(s, I) == a.value else []


def sums(series):
    return [q for q in sp.Add.make_args(series) if isinstance(q, sp.Sum)]


def coefficients(series, x, a, n, e, k=K):
    """the coefficients of (x - a)^0 .. (x - a)^k of the answer, as numbers"""
    u = sp.Dummy('u')
    head = sp.Add(*[q for q in sp.Add.make_args(series) if not isinstance(q, sp.Sum)])
    total = head
    for S in sums(series):
        t, (m, lo, hi) = S.function, S.limits[0]
        total += sp.Add(*[t.subs(m, i) for i in range(int(lo), int(lo) + k + 2)])
    P = sp.expand(total.subs(x, a + u))
    return [mp.re(build(P.coeff(u, j) if j else P.subs(u, 0))(e)) for j in range(k + 1)]


def function(f, x, e):
    """f as a function of a number: an integral from c to x by quadrature"""
    if isinstance(f, sp.Integral) and len(f.limits) == 1 and f.limits[0][2] == x and not f.limits[0][1].has(x):
        t, lo, _ = f.limits[0]
        H, c = build(f.function), mp.re(build(f.limits[0][1])(e))
        return lambda z: mp.quad(lambda s: H({**e, t: s}), [c, z])
    F = build(f)
    return lambda z: F({**e, x: z})


def total(series, x, z, e):
    """the sum of the answer at x = z"""
    out = mp.re(build(sp.Add(*[q for q in sp.Add.make_args(series) if not isinstance(q, sp.Sum)]))({**e, x: z}))
    for S in sums(series):
        t, (m, lo, hi) = S.function, S.limits[0]
        T = build(t)
        out += mp.nsum(lambda j: mp.re(T({**e, x: z, m: j})), [int(lo), mp.inf])
    return out


def inside(I, a):
    """a few places well inside the set"""
    if I == sp.Reals:
        return [a + q for q in (sp.Rational(-13, 10), sp.Rational(7, 10), sp.Rational(21, 10))]
    parts = I.args if isinstance(I, sp.Union) else [I]
    out = []
    for J in parts:
        if isinstance(J, sp.Interval):
            lo, hi = J.start, J.end
            if lo.is_finite and hi.is_finite:
                out += [lo + (hi - lo) * q for q in (sp.Rational(3, 10), sp.Rational(1, 2), sp.Rational(4, 5))]
            elif lo.is_finite:
                out += [lo + 1, lo + 3]
            elif hi.is_finite:
                out += [hi - 1, hi - 3]
    return out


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

    def taylor(self, v, method='step'):
        d = self.p.data
        e = _num(v)
        a = mp.re(build(d['a'])(e))
        g = function(d['f'], d['x'], e)
        y = mp.taylor(g, a, K) if method == 'step' else mp.taylor(g, a, K, method='quad', radius=mp.mpf('0.05'))
        return [mp.re(q) for q in y], e, a

    def check(self, ans, quick=False):
        d = self.p.data
        V = ans.value
        if not isinstance(V, sp.Tuple) or len(V) != 2 or not isinstance(V[1], sp.Set):
            return Verdict('no', 'the answer is not a series and a set of %s' % d['x'])
        series, I = V
        x, n = d['x'], d['n']
        try:
            with limit(self.seconds), mp.workdps(30):
                for v in self.envs():
                    y, e, a = self.taylor(v)
                    r = coefficients(series, x, d['a'], n, e)
                    for j, (p, q) in enumerate(zip(y, r)):
                        if not mp.isfinite(q) or abs(p - q) > mp.mpf('1e-12') * (1 + abs(p)):
                            return Verdict('wrong', 'the coefficient of (%s)^%d is %s by numerical differentiation, and the series gives %s' % (
                                x - d['a'], j, mp.nstr(p, 10), mp.nstr(q, 10)))
                    g = function(d['f'], x, e)
                    for z in [] if quick else inside(I, d['a']):
                        z = sp.N(z.subs(v), 30) if hasattr(z, 'subs') else z
                        s, want = total(series, x, mp.mpf(z), e), g(mp.mpf(z))
                        if abs(s - want) > mp.mpf('1e-8') * (1 + abs(want)):
                            return Verdict('wrong', 'at %s = %s the series sums to %s, and the function is %s' % (x, mp.nstr(z, 8), mp.nstr(s, 10), mp.nstr(want, 10)))
                    bad = self.edges(series, I, v)
                    if bad:
                        return bad
            return Verdict('yes')
        except TimeUp:
            return Verdict('no', 'the check took too long')
        except FAIL as z:
            return Verdict('no', 'the series could not be checked: %s' % z)
        finally:
            self.answer = V

    def edges(self, series, I, v):
        """the set, by the size of the terms at its ends, close to them on both sides and further away"""
        from .converges import Checker as Conv
        d = self.p.data
        x, n = d['x'], d['n']
        S = sums(series)
        if not S:
            return None if I == sp.Reals else Verdict('wrong', 'a polynomial equals the function for every %s' % x)
        q = Problem('converges', '', dict(f=S[0].function, k=n, a=S[0].limits[0][1], x=x))
        for z in Conv(q).places(I.subs(v) if hasattr(I, 'subs') else I):
            out = []
            for s in S:
                t = s.function.subs(v).subs(x, z)
                out.append(measure(t, s.limits[0][0]) if t != 0 else 'absolutely')
            if None in out:
                return Verdict('no', 'the sizes of the terms do not tell whether the series converges at %s = %s' % (x, z))
            diverges = out.count(DIV)
            if diverges > 1:
                return Verdict('no', 'two parts of the series diverge at %s = %s' % (x, z))
            if (diverges == 0) != bool(I.contains(z)):
                return Verdict('wrong', 'by the size of its terms the series %s at %s = %s' % ('converges' if diverges == 0 else 'diverges', x, z))
        return None

    def confirm(self, verdict, seconds=12):
        """the coefficients again, by integrals along a small circle"""
        d = self.p.data
        try:
            with limit(seconds), mp.workdps(30):
                for v in self.envs(1):
                    y, e, a = self.taylor(v, 'quad')
                    r = coefficients(self.answer[0], d['x'], d['a'], d['n'], e)
                    if all(abs(p - q) <= mp.mpf('1e-10') * (1 + abs(p)) for p, q in zip(y, r)):
                        verdict.level, verdict.second = 'twice', 'Taylor coefficients computed along a small circle'
                    else:
                        verdict.level, verdict.reason = 'no', 'the two numerical checks disagree'
        except (TimeUp,) + FAIL:
            pass
        return verdict


def describe(p, a, v):
    d = p.data
    out = dict(noun='power series', found='Worked out', columns=['', ''])
    if a is not None and v and v.level in ('yes', 'twice', 'partial'):
        s, I = a.value
        x = sp.latex(d['x'])
        out['statement'] = r'%s = %s \quad\text{for}\quad %s \in %s' % (tex(d['f']), sp.latex(s), x, brackets(I))
        out['tex'] = r'%s,\quad %s \in %s' % (sp.latex(s), x, brackets(I))
        out['text'] = '%s for %s in %s' % (str(s).replace('**', '^'), d['x'], brackets(I, False))
    out['check'] = 'The first %d coefficients were compared with Taylor coefficients worked out numerically, the sum with the function at places inside the interval, and the size of the terms far out at the ends of the interval, close to them and further away.' % (K + 1) + (
        ' Checked a second time by %s.' % v.second if v and v.level == 'twice' and v.second else '')
    return out


TYPE = register(ProblemType('powerseries', read, show, Checker, ['closed']))
