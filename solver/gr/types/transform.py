"""Integral transforms (defined in gr/kernels.py) and the inverse Laplace transform.

A forward transform is its defining integral, so it is solved and checked as a definite integral.
An inverse Laplace transform f(t) of F(s) is checked by transforming the answer back numerically,
and confirmed by inverting F numerically (Talbot's method).
"""
import itertools
import random
import re

import mpmath as mp
import sympy as sp

from .. import plain, quad
from ..clock import TimeUp, limit
from ..latex import Bad
from ..numeric import CannotEvaluate, build, cond
from ..problem import Problem, ProblemType, Verdict, register
from ..reader import is_latex, settle, split_conditions
from ..sample import aimed, rounds, spanned, values
from ..kernels import NAMES, kernel
from .integral import FAIL, Checker as IntegralChecker, _commas, _conditions, _num, tex

WORDS = {'laplace': 'laplace', 'fourier': 'fourier', 'fouriersin': 'fouriersin', 'fouriercos': 'fouriercos', 'mellin': 'mellin',
         'ilaplace': 'ilaplace', 'invlaplace': 'ilaplace', 'inverselaplace': 'ilaplace'}
DEFAULT = {'laplace': 's', 'fourier': 'k', 'fouriersin': 'k', 'fouriercos': 'k', 'mellin': 's', 'ilaplace': 't'}
DEFINITION = {'laplace': r'\mathcal{L}[f](s)=\int_0^\infty f(x)\,e^{-sx}\,\mathrm{d}x',
              'fourier': r'\mathcal{F}[f](\xi)=\frac{1}{\sqrt{2\pi}}\int_{-\infty}^{\infty} f(x)\,e^{i\xi x}\,\mathrm{d}x',
              'fouriersin': r'\mathcal{F}_s[f](\xi)=\sqrt{\tfrac{2}{\pi}}\int_0^\infty f(x)\sin(\xi x)\,\mathrm{d}x',
              'fouriercos': r'\mathcal{F}_c[f](\xi)=\sqrt{\tfrac{2}{\pi}}\int_0^\infty f(x)\cos(\xi x)\,\mathrm{d}x',
              'mellin': r'\mathcal{M}[f](s)=\int_0^\infty f(x)\,x^{s-1}\,\mathrm{d}x',
              'ilaplace': r'f(t)\ \text{such that}\ \int_0^\infty f(t)\,e^{-st}\,\mathrm{d}t=F(s)'}
SIGN = {'laplace': r'\mathcal{L}', 'fourier': r'\mathcal{F}', 'fouriersin': r'\mathcal{F}_{s}', 'fouriercos': r'\mathcal{F}_{c}',
        'mellin': r'\mathcal{M}', 'ilaplace': r'\mathcal{L}^{-1}'}


def read(t):
    body, words = split_conditions(t)
    if is_latex(body):
        return None
    m = re.match(r'\s*([A-Za-z_]+)\s*\((.*)\)\s*$', body, re.S)
    if not m or m[1].lower().replace('_', '') not in WORDS:
        return None
    kind = WORDS[m[1].lower().replace('_', '')]
    P = _commas(m[2])
    if len(P) == 1:                                        # laplace(t*sin(a*t)): its variable is the letter it most likely means
        from ..phrases import variable
        P = [P[0], variable(P[0], ('s', 'p') if kind == 'ilaplace' else ('t', 'x'), avoid=(DEFAULT[kind],))]
    if len(P) not in (2, 3):
        raise Bad('please type %s(f, x, s): the function, its variable and the new variable' % m[1])
    f, x = plain.read(P[0]), plain.read(P[1])
    s = plain.read(P[2]) if len(P) == 3 else sp.Symbol(DEFAULT[kind])
    if not x.is_Symbol or not s.is_Symbol or x == s:
        raise Bad('the two variables must be two different letters')
    if s in f.free_symbols:
        raise Bad('the new variable %s already appears in the function' % s)
    cs, whole = _conditions(words)
    return make(kind, f, x, s, cs, whole, t, halves=True)


def parity(f, x):
    """1 if f is even in x, -1 if odd, else 0."""
    g = f.subs(x, -x)
    for sign in (1, -1):
        try:
            if sp.simplify(g - sign * f) == 0:
                return sign
        except Exception:
            pass
    return 0


def make(kind, f, x, s, cs=(), whole=(), text='', halves=False):
    """With halves, a Fourier transform with nothing said about its variable is wanted for every real k:
    solve() finds it for k > 0, and for k < 0 from the transform of f(-x) at -k."""
    f = sp.sympify(f)
    if halves and kind == 'fourier' and not any(s in c.free_symbols for c in cs) and s not in whole:
        plus = make(kind, f, x, s, cs, whole, text)
        sign = parity(plus.data['f0'], plus.data['x'])
        minus = None if sign else make(kind, f.subs(x, -x), x, s, cs, whole, text)
        K = sp.Symbol(s.name, real=True)
        g, a, b = kernel(kind, plus.data['f0'], plus.data['x'], K)
        letters = sorted([q for q in plus.letters if q != plus.data['s']] + [K], key=str)
        assumed = [c for c in plus.assumed if plus.data['s'] not in c.free_symbols]
        return Problem('transform', text, dict(plus.data, f=g, s=K, halves=(plus, minus, sign)), letters, plus.conditions, assumed)
    new, assumed, ints = settle([f] + [c.lhs + c.rhs for c in cs], list(cs), set(whole), x)
    X = sp.Symbol(x.name, real=True)
    S = {**new, x: X}
    f = f.subs(S, simultaneous=True)
    if f.has(sp.zoo, sp.nan):
        raise Bad('the function is undefined')
    cs = [type(c)(c.lhs.xreplace(S), c.rhs.xreplace(S), evaluate=False) for c in cs]
    letters = [new[k] for k in sorted(new, key=str)]
    if kind == 'ilaplace':
        return Problem('ilaplace', text, dict(F=f, s=X, t=sp.Symbol(s.name, positive=True), x=X), letters, cs, assumed)
    T = new.get(s) or sp.Symbol(s.name, positive=True)
    if T not in letters:
        letters = sorted(letters + [T], key=str)
        if not any(T in c.free_symbols for c in cs):
            assumed = assumed + [sp.Gt(T, 0, evaluate=False)]
    g, a, b = kernel(kind, f, X, T)
    return Problem('transform', text, dict(f=g, x=X, a=a, b=b, kind=kind, f0=f, s=T), letters, cs, assumed)


def show(p):
    d = p.data
    if p.type == 'ilaplace':
        return r'%s\left[%s\right](%s)' % (SIGN['ilaplace'], sp.latex(d['F']), sp.latex(d['t']))
    return r'%s\left[%s\right](%s)' % (SIGN[d['kind']], sp.latex(d['f0']), sp.latex(d['s']))


class InverseChecker:
    """The answer f(t) must transform back to F(s) at sample values of s and the letters."""

    def __init__(self, p, seed=7, seconds=12):
        self.p, self.seconds = p, seconds
        self.rng = random.Random(seed)
        self.conds = p.conditions + p.assumed
        self.ints = {s for s in p.letters if s.is_integer}
        self.done, self.trouble, self.divergent = [], [], 0
        self.F = build(p.data['F'])

    def right(self, v):
        """The largest real part of a point where F has no value, or 0: F is a transform only to the right of it."""
        from ..scope import vanishing
        s, top = self.p.data['s'], mp.mpf(0)
        for g in vanishing(self.p.data['F'], set(self.p.letters) | {s}):
            g = g.subs({k: z for k, z in v.items() if k != s})
            if g.free_symbols == {s} and g.is_polynomial(s):
                try:
                    top = max([top] + [mp.mpf(str(sp.re(z))) for z in sp.Poly(g, s).nroots(n=20)])
                except FAIL + (sp.PolynomialError,):
                    pass
        return top

    def far(self, v, a, b):
        """A value of s far enough to the right."""
        top = self.right(v)
        return sp.Rational(self.rng.randint(a, b), 100) + (sp.Integer(int(mp.ceil(top))) if top > 2 else 0)

    def draw(self, extra=()):
        others = [s for s in self.p.letters if s != self.p.data['s']]
        tests = []
        for c in extra:
            try:
                tests.append(cond(c))
            except CannotEvaluate:
                pass
        for _ in range(30):
            v = values(others, self.conds + list(extra), self.rng, whole=self.ints) if others else {}
            if v is None:
                return
            v[self.p.data['s']] = self.far(v, 300, 900)
            try:
                if not all(t(_num(v)) for t in tests):
                    continue
                with mp.workdps(30):
                    y = mp.mpmathify(self.F(_num(v)))
            except FAIL:
                continue
            if mp.isfinite(y):
                yield v, y

    def more(self, good, extra):
        """Samples with a large and a small value for every letter."""
        others = [s for s in self.p.letters if s != self.p.data['s']]
        for v in itertools.chain(aimed(others, self.conds + list(extra), self.rng, self.ints, good),
                                 spanned(others, self.conds + list(extra), self.rng, self.ints, good)) if others else ():
            v[self.p.data['s']] = self.far(v, 700, 1300)
            try:
                with mp.workdps(30):
                    y = mp.mpmathify(self.F(_num(v)))
            except FAIL:
                continue
            if mp.isfinite(y):
                yield v, y

    def prepare(self, n=3):
        return []

    def check(self, ans, quick=False):
        s, t, good = self.p.data['s'], self.p.data['t'], []
        need = 1 if quick else 3
        f = ans.value.xreplace({t: sp.Symbol('t_', real=True)})
        T = sp.Symbol('t_', real=True)
        for (v, y), late in rounds(self.draw(ans.conditions), good, need, lambda: [] if quick else self.more(good, ans.conditions)):
            try:
                with limit(2 if late else self.seconds):
                    r, e = quad.integrate(f * sp.exp(-s * T), T, 0, sp.oo, v)
            except (TimeUp, quad.Diverges, quad.Unsure) + FAIL:
                continue
            if abs(r - y) > max(1e-9, 30 * float(e)) * max(abs(y), 1e-9):
                return Verdict('wrong', 'the answer does not transform back to the function', good + [(v, y, r)])
            good.append((v, y, r))
        if len(good) < need:
            return Verdict('no', 'the answer could not be transformed back numerically', good)
        return Verdict('yes', '', good)

    def confirm(self, verdict, seconds=8):
        """Invert F numerically at a few times and compare with the answer."""
        s, t = self.p.data['s'], self.p.data['t']
        v = {k: z for k, z in verdict.samples[0][0].items() if k != s}
        n = _num(v)
        try:
            with limit(seconds), mp.workdps(30):
                F = build(self.p.data['F'])
                G = build(self.answer)
                agreed, top = 0, self.right(v)
                for tt in (mp.mpf('0.7'), mp.mpf('1.9'), mp.mpf('3.1')):
                    want = mp.exp(top * tt) * mp.invertlaplace(lambda z: F({**n, s: z + top}), tt, method='talbot')
                    with mp.workdps(45):
                        again = mp.exp(top * tt) * mp.invertlaplace(lambda z: F({**n, s: z + top}), tt, method='talbot')
                    if abs(want - again) > 1e-10 * max(abs(want), 1e-6):
                        continue                    # the inversion is not reliable here, as next to a jump
                    got = G({**n, t: tt})
                    if abs(want - got) > 1e-8 * max(abs(want), 1e-6):
                        verdict.level, verdict.reason = 'no', 'the two numerical checks disagree'
                        return verdict
                    agreed += 1
                if agreed < 2:
                    return verdict
        except (TimeUp,) + FAIL:
            return verdict
        verdict.level, verdict.second = 'twice', 'numerical inversion'
        return verdict


class _Inverse(InverseChecker):
    def check(self, ans, quick=False):
        self.answer = ans.value
        return super().check(ans, quick)


def growth(f, x):
    """How fast f can grow, at most: r in e^(r x), from its exponentials with numbers."""
    r = 0
    for t in f.atoms(sp.exp, sp.sinh, sp.cosh):
        c = sp.re(t.args[0].coeff(x)) if t.args[0].is_polynomial(x) and sp.degree(t.args[0], x) == 1 else sp.S.Zero
        if c.is_number and c.is_real:
            r += max(c, 0) if isinstance(t, sp.exp) else abs(c)
    return int(sp.ceiling(r))


class TransformChecker(IntegralChecker):
    """For the Laplace transform of e^(7x), say, s has to be sampled beyond 7, or no integral has a value."""

    def __init__(self, p, *a, **k):
        super().__init__(p, *a, **k)
        r = growth(p.data['f0'], p.data['x']) if p.data['kind'] == 'laplace' else 0
        self.shift = r if r > 2 else 0

    def draw(self, extra=()):
        s = self.p.data['s']
        wide = self.p.data['kind'] in ('fourier', 'fouriersin', 'fouriercos')
        for i, v in enumerate(super().draw(() if self.shift else extra)):
            small = any(y is not None and s in w and abs(w[s]) < 3 for w, y, _ in self.done)
            if wide and small and s in v and i % 3 == 2:   # k from 3 to 9 too, once a small k is done: a transform may change formula, as that of sin(2x)/x does at k = 2
                w = {**v, s: sp.Rational(self.rng.randint(303, 909), 101) * (1 if v[s] >= 0 else -1)}
                if self.meets(w, self.conds) and self.meets(w, extra):
                    v = w
            if 'halves' in self.p.data and s in v and v[s] > 0 and len(self.done) % 2:
                v = {**v, s: -v[s]}                    # every real k: as many samples with k < 0
            if self.shift and s in v and v[s] <= self.shift:
                v = {**v, s: v[s] + self.shift}
                if not self.meets(v, self.conds):
                    continue
            if not self.shift or self.meets(v, extra):
                yield v

    def check(self, ans, quick=False):
        v = super().check(ans, quick)
        s = self.p.data['s']
        if v.level == 'yes' and self.p.data['kind'] in ('fourier', 'fouriersin', 'fouriercos') and v.samples and \
                all(s in w and abs(w[s]) >= 3 for w, _, _ in v.samples):
            return Verdict('no', 'no test value with k below 3', v.samples)   # the large ones alone may all fall where the transform is 0
        if v.level == 'yes' and not quick and ans.value.has(sp.Piecewise):
            return self.near_breaks(ans, v)
        return v

    def near_breaks(self, ans, v):
        """An answer in pieces along k is tested on both sides of each of its own breaks, which the samples may all miss."""
        from ..numeric import value
        s = self.p.data['s']
        cuts = set()
        for pw in ans.value.atoms(sp.Piecewise):
            for _, c in pw.args:
                for rel in c.atoms(sp.Rel):
                    for side in (rel.lhs, rel.rhs):
                        if not side.has(s):
                            cuts.add(side)
        base = {w: z for w, z in v.samples[0][0].items() if w != s}
        good = list(v.samples)
        for c in cuts:
            try:
                c = sp.Rational(str(sp.N(c.subs(base), 12)))
            except (TypeError, ValueError):
                continue
            if c <= 0:
                continue
            for z in (c * sp.Rational(4, 5), c * sp.Rational(19, 20), c * sp.Rational(21, 20), c * sp.Rational(6, 5)):
                for sg in ((1, -1) if 'halves' in self.p.data else (1,)):
                    w = {**base, s: sg * z}
                    if not self.meets(w, self.conds) or not self.meets(w, ans.conditions):
                        continue
                    y, e = self.calculate(w)
                    if y is None:
                        continue
                    try:
                        with mp.workdps(quad.DPS), limit(6):
                            r = value(ans.value, _num(w))
                    except (TimeUp,) + FAIL:
                        continue
                    if not mp.isfinite(r) or abs(y - r) > max(1e-9, 30 * float(e)) * max(abs(y), 1e-9):
                        return Verdict('wrong', 'the numbers differ next to a break of the answer', good + [(w, y, r)])
                    good.append((w, y, r))
        return Verdict('yes', v.reason, good)


def both(p, run):
    """The result of solve() for a Fourier transform at every real k, from its halves; else that of k > 0 alone."""
    from ..problem import Answer
    plus, minus, sign = p.data['halves']
    k = p.data['s']
    r = run(plus)

    def alone():
        p.data, p.letters, p.assumed = plus.data, plus.letters, plus.assumed
        return r
    good = lambda q: q['verdict'] is not None and q['verdict'].level in ('yes', 'twice')
    if not good(r) or any(plus.data['s'] in c.free_symbols for c in r['answer'].conditions):
        return alone()
    from ..present import tidy                         # each half in its simplest form; the whole is not simplified again
    A = tidy(r['answer'], r['checker'])
    a = A.value.xreplace({plus.data['s']: k})
    if sign:
        b = sign * a
    else:
        r2 = run(minus)
        if not good(r2) or any(minus.data['s'] in c.free_symbols for c in r2['answer'].conditions):
            return alone()
        b = tidy(r2['answer'], r2['checker']).value.xreplace({minus.data['s']: k})
    below = b.subs(k, -k)                               # the transform at k < 0
    rng, others = random.Random(5), [q for q in p.letters if q != k]
    samples = []
    for _ in range(4):
        v = values(others, p.conditions + p.assumed, rng) if others else {}
        if v is None:
            return alone()
        samples.append(v)

    def holds(c):
        try:
            for v, z in zip(samples, ('-0.6', '-1.7', '-2.9', '-0.35')):
                at = {**v, k: sp.Rational(z)}
                x, y = complex(sp.N(c.subs(at), 20)), complex(sp.N(below.subs(at), 20))
                if abs(x - y) > 1e-10 * (1 + abs(y)):
                    return False
            return True
        except Exception:
            return False
    up = a.subs(k, sp.Abs(k))

    def decay(t):                                       # e^(-k - i k) for k > 0 is e^(-|k| - i k) for every k
        terms = sp.Add.make_args(sp.expand(t.args[0]))
        return sp.exp(sp.Add(*[sp.Abs(k) * q / k if q.has(k) and not (q / k).has(k) and (q / k).is_real else q for q in terms]))
    tries = [a, up, sp.sign(k) * up, a.replace(lambda t: isinstance(t, sp.exp) and t.has(k), decay), sp.Piecewise((a, k >= 0), (below, True))]
    checker = TYPE.checker(p)
    for c in tries:
        if not holds(c):
            continue
        ans = Answer(c, A.engine, list(A.conditions), A.entry, A.steps)
        v = checker.check(ans)
        if v.level == 'yes':
            v = checker.confirm(v)
        if v.level in ('yes', 'twice'):
            return dict(r, good=[(ans, v)], answer=ans, verdict=v, checker=checker, numbers=checker.prepare())
    return alone()


TYPE = register(ProblemType('transform', read, show, TransformChecker, ['closed', 'sympy', 'maxima']))
INVERSE = register(ProblemType('ilaplace', lambda t: None, show, _Inverse, ['closed', 'sympy', 'maxima']))
