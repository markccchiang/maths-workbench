"""Approximations by the first terms of a Taylor series, with a bound for the error (gr/approximation.py):

    approx(cos(x), x, 0, pi/8, 0.0001)       how many terms give cos(pi/8) within 0.0001, their sum, and the bound
    approx(integrate(sin(t)/t, t, 0, x), x, 0, 1, 0.00001)     an integral, by its series integrated term by term
    approxerror(exp(x), x, 0, 1/3, 4)        the sum of the first 4 terms at x = 1/3, and a bound for the error
    approxwhere(cos(x), x, 0, 3, 0.0001)     the x for which the first 3 terms are within 0.0001 of cos x

The check works the function out at the point (an integral by quadrature) and sees that the error is within the bound,
and the bound within eps; it compares the sum of the first terms with the Taylor polynomial worked out numerically from
the function, when that is not too long; for approxwhere it looks at the error at places across the interval, up to its
ends."""
import re

import mpmath as mp
import sympy as sp

from .. import plain
from ..approximation import error, fewest, where
from ..clock import TimeUp, limit
from ..latex import Bad
from ..numeric import build
from ..powerseries import Cannot
from ..problem import Problem, ProblemType, Verdict, register
from ..reader import is_latex, split_conditions
from .integral import FAIL, _commas, tex
from .powerseries import function, read_f

NAMES = {'approx': 'fewest', 'approximate': 'fewest', 'approxerror': 'error', 'approxwhere': 'where'}
USE = {'fewest': 'please type approx(f, x, a, x0, eps): the fewest terms of the series of f about a whose sum at x0 is within eps',
       'error': 'please type approxerror(f, x, a, x0, N): the sum of the first N terms of the series of f about a at x0, and its error',
       'where': 'please type approxwhere(f, x, a, N, eps): the x for which the first N terms of the series of f about a are within eps'}
LONGEST = 16      # the highest power for which the Taylor polynomial is also worked out numerically


def exact(e):
    """0.001 as 1/1000"""
    return e.xreplace({q: sp.Rational(str(q)) for q in e.atoms(sp.Float)})


def read(t):
    body, words = split_conditions(t)
    if is_latex(body) or words:
        return None
    m = re.match(r'\s*(approximate|approxerror|approxwhere|approx)\s*\((.*)\)\s*$', body, re.S | re.I)
    if not m:
        return None
    mode = NAMES[m[1].lower()]
    P = _commas(m[2])
    if len(P) != 5:
        raise Bad(USE[mode])
    f, x = read_f(P[0]), plain.read(P[1])
    a, p4, p5 = (exact(plain.read(q)) for q in P[2:])
    if not x.is_Symbol or any(q.free_symbols for q in (a, p4, p5)):
        raise Bad(USE[mode] + ', with numbers for a, x0, N and eps')
    if not f.has(x):
        raise Bad('the function does not contain %s' % x)
    X = sp.Symbol(x.name, real=True)
    f = f.subs(x, X)
    if f.free_symbols - {X}:
        raise Bad('please give the function with numbers for its letters')
    d = dict(f=f, x=X, a=a, mode=mode, n=sp.Symbol('n', integer=True, nonnegative=True))
    if mode == 'fewest':
        d.update(x0=p4, eps=p5)
    elif mode == 'error':
        d.update(x0=p4, N=p5)
    else:
        d.update(N=p4, eps=p5)
    if 'N' in d and not (d['N'].is_Integer and d['N'] >= 1):
        raise Bad('the number of terms is a whole number, 1 or more')
    if 'eps' in d and not d['eps'].is_positive:
        raise Bad('eps is a positive number')
    return Problem('approx', t, d, [], [], [])


def show(p):
    d = p.data
    f, x, a = tex(d['f']), sp.latex(d['x']), sp.latex(d['a'])
    if d['mode'] == 'fewest':
        return r'%s \text{ at } %s = %s \text{ within } %s \text{, by its series about } %s' % (f, x, sp.latex(d['x0']), sp.latex(d['eps']), a)
    if d['mode'] == 'error':
        return r'%s \text{ at } %s = %s \text{, by the first } %s \text{ terms of its series about } %s' % (f, x, sp.latex(d['x0']), d['N'], a)
    return r'%s \text{ within } %s \text{ by the first } %s \text{ terms of its series about } %s' % (f, sp.latex(d['eps']), d['N'], a)


def work(p):
    d = p.data
    f, x, a, n = d['f'], d['x'], d['a'], d['n']
    if d['mode'] == 'fewest':
        N, S, B, said = fewest(f, x, a, d['x0'], d['eps'], n)
        return sp.Tuple(N, S, B), said
    if d['mode'] == 'error':
        S, B, said = error(f, x, a, d['x0'], int(d['N']), n)
        return sp.Tuple(S, B), said
    I, said = where(f, x, a, int(d['N']), d['eps'], n)
    return I, said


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


def taylor(f, x, a, N):
    """the first N nonzero Taylor coefficients, worked out numerically, as [(power, coefficient)], or None"""
    if f.has(sp.Integral):
        return None
    g = function(f, x, {})
    try:
        with mp.workdps(80):
            c = mp.taylor(g, mp.mpf(sp.N(a, 80)), LONGEST)
    except (ValueError, ZeroDivisionError, TypeError):
        return None
    out = [(k, q) for k, q in enumerate(c) if abs(q) > mp.mpf(10)**-30]
    return out[:N] if len(out) >= N else None


class Checker:
    def __init__(self, p, seed=7, seconds=40):
        self.p, self.seconds = p, seconds
        self.done, self.trouble, self.divergent = [], [], 0

    def prepare(self, n=3):
        return []

    def check(self, ans, quick=False):
        d = self.p.data
        V = ans.value
        try:
            with limit(self.seconds), mp.workdps(30):
                g = function(d['f'], d['x'], {})
                a = mp.mpf(sp.N(d['a'], 30))
                if d['mode'] in ('fewest', 'error'):
                    if not isinstance(V, sp.Tuple) or len(V) != (3 if d['mode'] == 'fewest' else 2):
                        return Verdict('no', 'the answer is not in the form of an approximation')
                    N, S, B = (V if d['mode'] == 'fewest' else (d['N'],) + tuple(V))
                    x0 = mp.mpf(sp.N(d['x0'], 30))
                    S_, B_, want = mp.mpf(sp.N(S, 30)), mp.mpf(sp.N(B, 30)), g(x0)
                    if abs(want - S_) > B_ * (1 + mp.mpf('1e-12')):
                        return Verdict('wrong', 'the error is %s, more than the bound %s' % (mp.nstr(abs(want - S_), 6), mp.nstr(B_, 6)))
                    if d['mode'] == 'fewest' and B_ > mp.mpf(sp.N(d['eps'], 30)):
                        return Verdict('wrong', 'the bound %s is more than %s' % (mp.nstr(B_, 6), d['eps']))
                    T = taylor(d['f'], d['x'], d['a'], int(N)) if int(N) <= LONGEST else None
                    if T is not None:
                        P = sum(q * (x0 - a)**k for k, q in T)
                        if T[-1][0] <= LONGEST - 4 and abs(P - S_) > mp.mpf('1e-8') * (1 + abs(S_)):
                            return Verdict('wrong', 'the first %s terms sum to %s by the numerical Taylor coefficients, not %s' % (N, mp.nstr(P, 10), mp.nstr(S_, 10)))
                    return Verdict('yes')
                if not isinstance(V, sp.Interval):
                    return Verdict('no', 'the answer is not an interval')
                T = taylor(d['f'], d['x'], d['a'], int(d['N']))
                if T is None or T[-1][0] > LONGEST - 4:
                    return Verdict('no', 'the Taylor polynomial could not be worked out numerically')
                eps = mp.mpf(sp.N(d['eps'], 30))
                lo, hi = mp.mpf(sp.N(V.start, 30)), mp.mpf(sp.N(V.end, 30))
                for z in [lo + (hi - lo) * mp.mpf(q) for q in (0, '0.001', '0.1', '0.3', '0.5', '0.7', '0.9', '0.999', 1)]:
                    z = mp.mpf(z)
                    e = abs(g(z) - sum(q * (z - a)**k for k, q in T))
                    if e > eps * (1 + mp.mpf('1e-9')):
                        return Verdict('wrong', 'at %s = %s the error is %s, more than %s' % (d['x'], mp.nstr(z, 8), mp.nstr(e, 6), d['eps']))
                return Verdict('yes')
        except TimeUp:
            return Verdict('no', 'the check took too long')
        except FAIL as z:
            return Verdict('no', 'the approximation could not be checked: %s' % z)

    def confirm(self, verdict, seconds=12):
        return verdict


def describe(p, a, v):
    d = p.data
    out = dict(noun='approximation', found='Worked out', columns=['', ''])
    if a is not None and v and v.level in ('yes', 'twice', 'partial'):
        V = a.value
        x = sp.latex(d['x'])
        if d['mode'] == 'fewest':
            N, S, B = V
            out['statement'] = r'%s \text{ terms: } %s \approx %s,\ \text{error} \le %s' % (N, sp.latex(S), sp.latex(sp.N(S, 10)), sp.latex(sp.N(B, 4)))
            out['tex'] = out['statement']
            out['text'] = '%s terms: %s, error at most %s' % (N, sp.N(S, 10), sp.N(B, 4))
        elif d['mode'] == 'error':
            S, B = V
            out['statement'] = r'%s \approx %s,\ \text{error} \le %s \approx %s' % (sp.latex(S), sp.latex(sp.N(S, 10)), sp.latex(B), sp.latex(sp.N(B, 4)))
            out['tex'] = out['statement']
            out['text'] = '%s, error at most %s' % (sp.N(S, 10), sp.N(B, 4))
        else:
            out['statement'] = r'%s \in %s \approx [%s, %s]' % (x, sp.latex(V), sp.latex(sp.N(V.start, 5)), sp.latex(sp.N(V.end, 5)))
            out['tex'] = out['statement']
            out['text'] = '%s in [%s, %s]' % (d['x'], sp.N(V.start, 5), sp.N(V.end, 5))
    out['check'] = 'The function was worked out at the point and the error compared with the bound; the first terms were compared with the Taylor polynomial worked out numerically.' if d['mode'] != 'where' else (
        'The error of the first terms, from the Taylor polynomial worked out numerically, was found at places across the interval, up to its ends.')
    return out


TYPE = register(ProblemType('approx', read, show, Checker, ['closed']))
