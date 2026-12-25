"""The sum of a Fourier series at a point:   fouriervalue(sign(x), x, -pi, pi, 0)     fouriervalue(x^2, x, -pi, pi, pi)

The function on (a, b) is repeated with the period b - a. By Dirichlet's theorem the Fourier series of a piecewise smooth
function converges at every point to the mean of the limits of the function from the left and from the right; at an end
of the interval these are the limits at the other end and this one. The check works the two limits out numerically, by
the function at points ever closer on each side."""
import random
import re

import mpmath as mp
import sympy as sp

from .. import plain
from ..clock import TimeUp, limit
from ..latex import Bad
from ..numeric import build
from ..problem import Problem, ProblemType, Verdict, register
from ..reader import is_latex, settle, split_conditions
from ..sample import values
from ..worked import L, node
from .integral import FAIL, _commas, _conditions, _num, tex

USE = 'please type fouriervalue(f, x, a, b, p): the sum at x = p of the Fourier series of f on (a, b), as in fouriervalue(sign(x), x, -pi, pi, 0)'


class Cannot(Exception):
    pass


def read(t):
    body, words = split_conditions(t)
    if is_latex(body):
        return None
    m = re.match(r'\s*fourier_?value\s*\((.*)\)\s*$', body, re.S | re.I)
    if not m:
        return None
    P = _commas(m[1])
    if len(P) != 5:
        raise Bad(USE)
    f, x, a, b, p = (plain.read(q) for q in P)
    if not x.is_Symbol or any(x in q.free_symbols or q.has(sp.oo) for q in (a, b, p)):
        raise Bad(USE)
    cs, whole = _conditions(words)
    new, assumed, _ = settle([f, a, b, p] + [c.lhs + c.rhs for c in cs], list(cs), set(whole), x)
    X = sp.Symbol(x.name, real=True)
    S = {**new, x: X}
    f, a, b, p = (e.subs(S, simultaneous=True) for e in (f, a, b, p))
    fix = [type(c)(c.lhs.xreplace(S), c.rhs.xreplace(S), evaluate=False) for c in cs]
    letters = [new[s] for s in sorted(new, key=str)]
    v = values(letters, fix + assumed, random.Random(1), whole={s for s in letters if s.is_integer}) if letters else {}
    if v is None:
        raise Bad('the conditions on the letters cannot be met')
    if not sp.N((b - a).subs(v)) > 0:
        raise Bad('the second end must be larger than the first')
    return Problem('fouriervalue', t, dict(f=f, x=X, a=a, b=b, p=p), letters, fix, assumed)


def show(p):
    d = p.data
    return r'\text{the Fourier series of } f(%s) = %s,\ %s < %s < %s, \text{ at } %s = %s' % (
        sp.latex(d['x']), tex(d['f']), sp.latex(d['a']), sp.latex(d['x']), sp.latex(d['b']), sp.latex(d['x']), sp.latex(d['p']))


def work(p):
    d = p.data
    f, x, a, b, q = d['f'], d['x'], d['a'], d['b'], d['p']
    T = sp.simplify(b - a)
    k = sp.simplify((q - a) / T)
    if not k.is_number:
        raise Cannot('where the point lies')
    k = sp.floor(k)
    q0 = sp.simplify(q - k * T)                          # the same point of the period, a <= q0 < b
    said = []
    if k != 0:
        said.append(node('The function is repeated with the period $%s$, so the sum at $%s = %s$ is the sum at $%s = %s$' % (L(T), L(x), L(q), L(x), L(q0))))
    try:
        with limit(20):
            if sp.simplify(q0 - a) == 0:
                left, right = sp.limit(f, x, b, '-'), sp.limit(f, x, a, '+')
                where = ('$%s$ is an end of the interval: on the left of it the repeated function comes from the other end, $%s = %s$' % (
                    L(q0), L(x), L(b)))
                lt = 'f(%s - 0) = %s' % (L(b), L(left))
                rt = 'f(%s + 0) = %s' % (L(a), L(right))
            else:
                left, right = sp.limit(f, x, q0, '-'), sp.limit(f, x, q0, '+')
                where = None
                lt = 'f(%s - 0) = %s' % (L(q0), L(left))
                rt = 'f(%s + 0) = %s' % (L(q0), L(right))
    except (TimeUp, NotImplementedError, ValueError, TypeError) as e:
        raise Cannot('the limits') from e
    if not (left.is_finite and right.is_finite) or left.has(sp.Limit) or right.has(sp.Limit):
        raise Cannot('the limits')
    s = sp.simplify((left + right) / 2)
    said.append(node("By Dirichlet's theorem the Fourier series of a piecewise smooth function converges at each point to the mean of the limits of the function from the left and from the right"))
    if where:
        said.append(node(where))
    said.append(node('$%s$ and $%s$' % (lt, rt)))
    same = sp.simplify(left - right) == 0
    said.append(node('So the sum is $%s$%s' % (L(s), ', the value of the function there, which is continuous there' if same and where is None else
                                                ': the limits are the same, so the repeated function is continuous there' if same else '')))
    return s, said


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
    return said if sp.simplify(v - a.value) == 0 else []


class Checker:
    def __init__(self, p, seed=7, seconds=30):
        self.p, self.seconds = p, seconds
        self.rng = random.Random(seed)
        self.done, self.trouble, self.divergent = [], [], 0

    def prepare(self, n=3):
        return []

    def envs(self, n=3):
        p = self.p
        out = []
        for _ in range(n if p.letters else 1):
            v = values(p.letters, p.conditions + p.assumed, self.rng, whole={s for s in p.letters if s.is_integer}) if p.letters else {}
            if v is None:
                raise ValueError('no values for the letters')
            out.append(v)
        return out

    def check(self, ans, quick=False):
        d = self.p.data
        V = ans.value
        try:
            with limit(self.seconds), mp.workdps(40):
                for v in self.envs():
                    e = _num(v)
                    F = build(d['f'])
                    g = lambda z: mp.re(F({**e, d['x']: z}))
                    a, b, q = (mp.re(build(z)(e)) for z in (d['a'], d['b'], d['p']))
                    T = b - a
                    q0 = q - mp.floor((q - a) / T + mp.mpf('1e-30')) * T
                    hs = [mp.mpf(10)**-k for k in (16, 20, 24)]
                    if abs(q0 - a) < mp.mpf('1e-25'):
                        left, right = [g(b - h) for h in hs], [g(a + h) for h in hs]
                    else:
                        left, right = [g(q0 - h) for h in hs], [g(q0 + h) for h in hs]
                    if any(abs(z[0] - z[-1]) > mp.mpf('1e-10') * (1 + abs(z[-1])) for z in (left, right)):
                        return Verdict('no', 'the function does not settle near the point')
                    want = (left[-1] + right[-1]) / 2
                    got = mp.re(build(V)(e))
                    if abs(want - got) > mp.mpf('1e-8') * (1 + abs(want)):
                        return Verdict('wrong', 'the mean of the limits from the two sides is %s, and the answer is %s' % (mp.nstr(want, 10), mp.nstr(got, 10)))
            return Verdict('yes')
        except TimeUp:
            return Verdict('no', 'the check took too long')
        except FAIL as z:
            return Verdict('no', 'the value could not be checked: %s' % z)

    def confirm(self, verdict, seconds=12):
        return verdict


def describe(p, a, v):
    d = p.data
    out = dict(noun='sum of the Fourier series', found='Worked out', columns=['', ''])
    if a is not None and v and v.level in ('yes', 'twice', 'partial'):
        out['statement'] = r'S(%s) = %s' % (sp.latex(d['p']), sp.latex(a.value))
        out['tex'] = sp.latex(a.value)
        out['text'] = str(a.value).replace('**', '^')
    out['check'] = 'The limits of the function from the two sides of the point were worked out numerically and their mean compared with the answer.'
    return out


TYPE = register(ProblemType('fouriervalue', read, show, Checker, ['closed']))
