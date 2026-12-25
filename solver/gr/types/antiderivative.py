"""Indefinite integrals: an answer is right when its derivative is the integrand.

Checked at sample values of the letters and of x; confirmed by comparing F(t2) - F(t1) with the definite
integral from t1 to t2, calculated by the integrator. Constants added to an answer cannot be seen, as they should not.
"""
import itertools
import random
import time

import mpmath as mp
import sympy as sp

from .. import quad
from ..clock import TimeUp, limit
from ..latex import Bad
from ..numeric import CannotEvaluate, build, cond, fn, value
from ..problem import Answer, Problem, ProblemType, Verdict, register
from ..reader import settle
from ..sample import aimed, signed, spanned, spread_values, values
from .integral import FAIL, _num, tex

NEEDED = 4
DPS = 30


def make(f, x, cs=(), whole=(), text=''):
    f = sp.sympify(f)
    new, assumed, ints = settle([f] + [c.lhs + c.rhs for c in cs], list(cs), set(whole), x)
    X = sp.Symbol('x_' if any(s.name == 'x' for s in new) else 'x', real=True) if x.name == 'x' else sp.Symbol(x.name, real=True)
    S = {**new, x: X}
    f = f.subs(S, simultaneous=True)
    if f.has(sp.zoo, sp.nan):
        raise Bad('the integrand is undefined')
    cs = [type(c)(c.lhs.xreplace(S), c.rhs.xreplace(S), evaluate=False) for c in cs]
    return Problem('indefinite', text, dict(f=f, x=X), [new[k] for k in sorted(new, key=str)], cs, assumed)


def show(p):
    d = p.data
    return r'\int %s\,\mathrm{d}%s' % (tex(d['f']), sp.latex(d['x']))


def real(y):
    return mp.isfinite(y) and not (isinstance(y, mp.mpc) and abs(y.imag) > mp.mpf(10)**(5 - DPS) * max(1, abs(y.real)))


class Checker:
    def __init__(self, p, seed=7, seconds=12):
        self.p, self.seconds = p, seconds
        self.rng = random.Random(seed)
        self.x = p.data['x']
        self.conds = p.conditions + p.assumed
        self.ints = {s for s in p.letters if s.is_integer}
        self.done = []                     # [(values with x, integrand)]
        self.trouble = []
        self.divergent = 0
        self.f = build(p.data['f'])

    def draw(self, extra=()):
        tests = []
        for c in extra:
            try:
                tests.append(cond(c))
            except CannotEvaluate:
                pass
        for v, y in self.done:
            try:
                if all(t(_num(v)) for t in tests):
                    yield v, y
            except FAIL:
                continue
        allowed = []
        for c in self.conds + list(extra):
            try:
                allowed.append(cond(c))
            except CannotEvaluate:
                pass
        for i in range(30):
            v = spread_values(self.p.letters + [self.x], self.conds + list(extra), self.rng, self.ints, i)
            if v is None:
                return
            if i % 2:                       # x below 0 too, where the conditions allow it: an answer must hold there as well
                w = {**v, self.x: -v[self.x]}
                try:
                    if all(t(_num(w)) for t in allowed):
                        v = w
                except FAIL + (CannotEvaluate,):
                    pass
            try:
                with mp.workdps(DPS):
                    y = mp.mpmathify(self.f(_num(v)))
            except FAIL:
                continue
            if not real(y) or abs(y) > 1e12:
                continue
            self.done.append((v, y))
            yield v, y

    def prepare(self, n=NEEDED):
        got = []
        for v, y in self.draw():
            got.append((v, y))
            if len(got) >= n:
                break
        if not got:
            self.trouble.append('no values were found where the integrand is real')
        return []                           # there is no single number to show for an indefinite integral

    def check(self, ans, quick=False):
        self.answer_value, self.jumps = ans.value, False
        x, good, seen = self.x, [], []
        need = 1 if quick else NEEDED
        try:
            F = build(ans.value)
        except CannotEvaluate as z:
            return Verdict('no', 'the answer could not be calculated: %s' % z)
        holes = []
        for v, y in self.draw(ans.conditions):
            if v in seen:
                continue
            seen.append(v)
            n = _num(v)
            try:
                with mp.workdps(DPS), limit(6):
                    def g(t):
                        n[x] = t
                        return F(n)
                    t0 = n[x]
                    r = mp.diff(g, t0)
                    n[x] = t0
            except TimeUp:
                return Verdict('no', 'the answer could not be calculated in time', good)
            except FAIL:
                holes.append(v)
                continue
            if not mp.isfinite(r):
                holes.append(v)
                continue
            if abs(y - r) > mp.mpf('1e-12') * max(abs(y), mp.mpf('1e-10')):
                return Verdict('wrong', 'its derivative is not the integrand', good + [(v, y, r)])
            good.append((v, y, r))
            if len(good) >= need:
                break
        if len(good) < need:
            return Verdict('no', (self.trouble or ['too few test values'])[-1], good)
        if not quick:
            for v, y in self.draw(ans.conditions):           # a few more points, only to see that the answer exists there
                if v in seen:
                    continue
                seen.append(v)
                try:
                    with mp.workdps(DPS), limit(3):
                        z = mp.mpmathify(F(_num(v)))
                    if not mp.isfinite(z):
                        holes.append(v)
                except TimeUp:
                    break
                except FAIL:
                    holes.append(v)
                if len(seen) >= 12:
                    break
        if holes and not ans.conditions:
            return Verdict('no', 'the answer is undefined at some values where the integrand is defined, for example %s' % ', '.join(
                '%s = %s' % (k, z) for k, z in sorted(holes[0].items(), key=lambda q: str(q[0]))), good)
        if not quick:
            # with each set of the letters' values: a jump may lie outside the range of one, or be small beside its values
            sets = {tuple((k, z) for k, z in sorted(w.items(), key=lambda q: str(q[0])) if k != x): w for w, _, _ in good}
            xs = [_num(w)[x] for w, _, _ in good]
            self.until = time.monotonic() + 4
            p = next((q for q in (self.jump(F, w, xs, conds=ans.conditions) for w in sets.values()) if q is not None), None)
            if p is not None:
                self.jumps = True
                return Verdict('no', 'the answer jumps at %s = %s, where the integrand is bounded' % (x, mp.nstr(p, 8)), good)
            both = signed(self.p.letters + [x], self.conds + list(ans.conditions), self.rng, self.ints, good)
            for v in itertools.chain(both, aimed(self.p.letters + [x], self.conds + list(ans.conditions), self.rng, self.ints, good, letters=self.p.letters, again=12),
                                     spanned(self.p.letters + [x], self.conds + list(ans.conditions), self.rng, self.ints, good)):
                n = _num(v)                                  # a large and a small value for every letter
                try:
                    with mp.workdps(DPS), limit(2):
                        y = mp.mpmathify(self.f(n))
                        t0 = n[x]
                        r = mp.diff(lambda t: F({**n, x: t}), t0)
                except (TimeUp,) + FAIL:
                    continue
                if not real(y) or abs(y) > 1e12 or not mp.isfinite(r):
                    continue
                if abs(y - r) > mp.mpf('1e-12') * max(abs(y), mp.mpf('1e-10')):
                    return Verdict('wrong', 'its derivative is not the integrand', good + [(v, y, r)])
                good.append((v, y, r))
        return Verdict('yes', '', good)

    def jump(self, F, v, xs=(), conds=()):
        """As scan(); when the fine scan runs out of time, a coarse one still covers the whole range."""
        fine = time.monotonic() < self.until                  # for slow answers the later sets get the coarse scan only
        for per, most, least, seconds in ((60, 900, 120, 5), (8, 40, 24, 2))[0 if fine else 1:]:
            try:
                return self.scan(F, v, xs, per=per, most=most, least=least, conds=conds, seconds=seconds)
            except TimeUp:
                continue
        return None

    def scan(self, F, v, xs=(), width=2, per=60, most=900, least=120, conds=(), seconds=5):
        """A point near the test value where the answer jumps although the integrand stays bounded: there the
        answer is not one antiderivative (a constant added on part of the range, a log on the wrong branch, a
        tan(x/2) substitution, a removable gap as in sin 6x / cos 3x). Jumps at poles of the integrand, as of
        ln x across 0, are allowed, and so are jumps outside the answer's own conditions. None when there is no such point; TimeUp when it cannot be told in time."""
        x = self.x
        try:
            others = {k: z for k, z in _num(v).items() if k != x}
            f = fn(self.p.data['f'], x, others)
            G = lambda t: F({**others, x: t})
            inside = [cond(c) for c in list(conds) + self.conds if x in c.free_symbols]
            xs = list(xs) or [_num(v)[x]]
            lo, hi = min(xs) - width, max(xs) + width          # across all the test points, and a little beyond
            steps = int(min(most, max(least, per * (hi - lo))))

            def at(t):
                """(F, integrand) at t, or None where either cannot be used."""
                try:
                    if not all(c({**others, x: t}) for c in inside):
                        return None
                    Y, y = G(t), f(t)
                except FAIL:
                    return None
                return (Y, y) if mp.isfinite(Y) and real(y) else None

            def gap(a, b, A, B):
                """How far F(b) - F(a) is from the trapezoid estimate of the integral."""
                return abs((B[0] - A[0]) - (b - a) * (A[1] + B[1]) / 2) if A and B else None

            with mp.workdps(DPS), limit(seconds):
                a = lo
                A = at(a)
                for i in range(1, steps + 1):
                    b = lo + (hi - lo) * i / mp.mpf(steps)
                    B = at(b)
                    l, r, L, R = a, b, A, B
                    a, A = b, B
                    g = gap(l, r, L, R)
                    if g is None or g < mp.mpf('1e-2') * (1 + abs(L[0]) + abs(R[0])):
                        continue
                    for _ in range(32):                                        # keep the half where the gap is
                        m = l + (r - l) * mp.mpf('0.49')                       # not the middle, which may be the point itself
                        M = at(m)
                        if M is None:
                            break
                        if gap(l, m, L, M) >= gap(m, r, M, R):
                            r, R = m, M
                        else:
                            l, L = m, M
                    g = gap(l, r, L, R)
                    if r - l > mp.mpf('1e-6') or (abs(L[1]) + abs(R[1])) * (r - l) > mp.mpf('1e-3') * g:
                        continue                                               # not narrowed down, or a pole: a jump is allowed there
                    if g > mp.mpf('1e-4') * (1 + abs(L[0]) + abs(R[0])):
                        return (l + r) / 2
        except Exception:                       # not TimeUp, which is the caller's to handle
            return None
        return None

    def repaired(self, ans):
        """After check() turned an answer down because it jumps: the first repaired form that passes, as
        (answer, verdict), or None."""
        from ..repair import repairs
        if not self.jumps:
            return None
        try:
            with limit(8):
                for r, what in repairs(ans.value, self.x):
                    a = Answer(r, ans.engine, ans.conditions, ans.entry, ans.steps + [what])
                    v = self.check(a)
                    if v.level == 'yes':
                        return a, v
        except Exception:
            pass
        except TimeUp:
            pass
        return None

    def confirm(self, verdict, seconds=6):
        """F(t2) - F(t1) against the definite integral from t1 to t2."""
        x, f = self.x, self.p.data['f']
        for v, y, r in verdict.samples[:3]:
            n = _num(v)
            t1 = n[x]
            others = {k: z for k, z in v.items() if k != x}
            for t2 in (v[x] * sp.Rational(3, 2), v[x] * sp.Rational(2, 3), v[x] + sp.Rational(1, 4)):
                try:
                    with limit(seconds):
                        I, e = quad.integrate(f, x, v[x], t2, others)
                        with mp.workdps(DPS):
                            G = fn(self.answer_value, x, {k: z for k, z in n.items() if k != x})
                            d = G(mp.mpf(int(t2.p)) / int(t2.q)) - G(t1)
                except (TimeUp, quad.Diverges, quad.Unsure) + FAIL:
                    continue
                if not real(d) or not mp.isfinite(I) or abs(I) < 1e-8:
                    continue
                if abs(mp.re(d) - I) <= max(1e-9, 30 * float(e)) * abs(I):
                    verdict.level, verdict.second = 'twice', 'the integrator'
                else:
                    verdict.level, verdict.reason = 'no', 'the two numerical checks disagree'
                return verdict
        return verdict


TYPE = register(ProblemType('indefinite', lambda t: None, show, Checker, ['closed', 'sympy', 'maxima']))
