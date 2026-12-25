"""Fourier series:   fourierseries(x^2, x, -pi, pi)     fourierseries(sign(x), x, -L, L)

The function on (a, b) is repeated with the period b - a. The coefficients (gr/fourier.py) are checked by numerical integration for
many n, and a second time by Parseval's equation, which holds all of them."""
import random
import re

import mpmath as mp
import sympy as sp

from .. import plain
from ..clock import TimeUp, limit
from ..closed import FOLDS
from ..fourier import NotThisKind, coefficient, coefficients, index, packed, partial, written
from ..fourier import steps as worked
from ..latex import Bad
from ..numeric import build
from ..problem import Problem, ProblemType, Verdict, register
from ..reader import is_latex, settle, split_conditions
from ..sample import values
from .integral import FAIL, _commas, _conditions, _num, tex

USE = 'please type fourierseries(f, x, a, b), as in fourierseries(x^2, x, -pi, pi)'


def read(t):
    body, words = split_conditions(t)
    if is_latex(body):
        return None
    m = re.match(r'\s*fourier_?series\s*\((.*)\)\s*$', body, re.S | re.I)
    if not m:
        return None
    P = _commas(m[1])
    if len(P) != 4:
        raise Bad(USE)
    f, x, a, b = (plain.read(q) for q in P)
    if not x.is_Symbol:
        raise Bad(USE)
    if x in a.free_symbols | b.free_symbols or a.has(sp.oo) or b.has(sp.oo):
        raise Bad('the two ends must be finite and free of %s: the function is repeated with the period b - a' % x)
    cs, whole = _conditions(words)
    new, assumed, _ = settle([f, a, b] + [c.lhs + c.rhs for c in cs], list(cs), set(whole), x)
    X = sp.Symbol(x.name, real=True)
    S = {**new, x: X}
    f, a, b = (e.subs(S, simultaneous=True) for e in (f, a, b))
    fix = [type(c)(c.lhs.xreplace(S), c.rhs.xreplace(S), evaluate=False) for c in cs]
    letters = [new[s] for s in sorted(new, key=str)]
    p = Problem('fourierseries', t, dict(f=f, x=X, a=a, b=b, n=index(letters + [X])), letters, fix, assumed)
    v = values(letters, fix + assumed, random.Random(1), whole={s for s in letters if s.is_integer}) if letters else {}
    if v is None:
        raise Bad('the conditions on the letters cannot be met')
    if not sp.N((b - a).subs(v)) > 0:
        raise Bad('the second end must be larger than the first')
    return p


def show(p):
    d = p.data
    return r'f(%s) = %s,\quad %s < %s < %s' % (sp.latex(d['x']), tex(d['f']), sp.latex(d['a']), sp.latex(d['x']), sp.latex(d['b']))


def find(p):
    try:
        return packed(coefficients(p))
    except NotThisKind:
        return None
    except (ValueError, TypeError, ZeroDivisionError, NotImplementedError, AttributeError, sp.PolynomialError, RecursionError):
        return None


def steps(p, a):
    return worked(p, a)


def sums(p, v):
    d = p.data
    w = 2 * sp.pi / (d['b'] - d['a'])
    return [partial(v, d['n'], w, d['x'], N) for N in (3, 10)]


class Checker:
    def __init__(self, p, seed=7, seconds=25):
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

    def ground(self, v):
        """f as a function of numbers, the ends, and the places between them where it has a corner or a jump."""
        d, e = self.p.data, _num(v)
        F, a, b = build(d['f']), mp.re(build(d['a'])(e)), mp.re(build(d['b'])(e))
        H = [h for t in d['f'].atoms(*FOLDS) for h in ([t.args[0] - q for q in t.args[1:]] if isinstance(t, (sp.Max, sp.Min)) else [t.args[0]]) if h.has(d['x'])]
        cuts = set()
        for h in map(build, H):
            g = lambda t: mp.re(h({**e, d['x']: t}))
            T = [a + (b - a) * (j + mp.mpf('.37')) / 997 for j in range(997)]
            for s, t in zip(T, T[1:]):
                if g(s) * g(t) < 0:
                    for _ in range(110):
                        m = (s + t) / 2
                        s, t = (s, m) if g(s) * g(m) <= 0 else (m, t)
                    cuts.add((s + t) / 2)
        return (lambda t: mp.re(F({**e, d['x']: t}))), a, b, sorted(cuts)

    def check(self, ans, quick=False):
        d, n, seen = self.p.data, self.p.data['n'], []
        try:
            with limit(self.seconds), mp.workdps(25):
                for v in self.envs():
                    f, a, b, cuts = self.ground(v)
                    T, e = b - a, _num(v)
                    num = lambda z: mp.re(build(sp.sympify(z))(e))
                    E = [a, *cuts, b]

                    def whole(g, j):
                        P = [p + (q - p) * mp.mpf(i) / m for p, q in zip(E, E[1:]) for m in [max(1, int(mp.ceil(2 * j * (q - p) / T)))] for i in range(m)] + [b]
                        return mp.quad(g, P)
                    J = [1, 2, 3] if quick else [1, 2, 3, 4, 5, 6, 7, 8, self.rng.randint(9, 14), self.rng.randint(15, 24)]
                    J = sorted(set(J) | {int(s[0]) for s in ans.value[3:]})
                    size = whole(lambda t: abs(f(t)), 4) / T + mp.mpf('1e-30')
                    y, r = whole(f, 4) / T, num(ans.value[0])
                    rows = [('mean', y, r)]
                    for j in J:
                        A, B = coefficient(ans.value, n, j)
                        for z, w in ((A, mp.cos), (B, mp.sin)):
                            rows.append(('%s_%d' % ('a' if w == mp.cos else 'b', j), 2 / T * whole(lambda t: f(t) * w(2 * mp.pi * j * t / T), j), num(z)))
                    for name, y, r in rows:
                        if not mp.isfinite(r) or abs(y - r) > mp.mpf('1e-11') * size:
                            return Verdict('wrong', 'the integral for %s is %s, and the formula gives %s' % (name, mp.nstr(y, 10), mp.nstr(r, 10)), seen)
                    seen.append((v, rows[1 + 2 * len(J) // 2][1], rows[1 + 2 * len(J) // 2][2]))
            return Verdict('yes', '', [])
        except TimeUp:
            return Verdict('no', 'the check took too long')
        except FAIL as z:
            return Verdict('no', 'the coefficients could not be checked: %s' % z)
        finally:
            self.answer = ans.value

    def confirm(self, v, seconds=12):
        """Parseval: the mean of f^2 is mean^2 + half the sum of a_n^2 + b_n^2."""
        n = self.p.data['n']
        try:
            with limit(seconds), mp.workdps(20):
                z = self.envs(1)[0]
                f, a, b, cuts = self.ground(z)
                e, V = _num(z), self.answer
                want = mp.quad(lambda t: f(t)**2, [a, *cuts, b]) / (b - a)
                A, B = build(V[1]), build(V[2])
                alone = {int(s[0]): [build(q) for q in s[1:]] for s in V[3:]}
                total, at = mp.re(build(V[0])(e))**2, {}
                for j in range(1, 961):
                    F, G = alone.get(j, (A, B))
                    total += (mp.re(F({**e, n: mp.mpf(j)}))**2 + mp.re(G({**e, n: mp.mpf(j)}))**2) / 2
                    if j in (240, 480, 960):
                        at[j] = total
                # the rest falls like 1/N, then 1/N^2: two steps towards the limit
                u, w = 2 * at[480] - at[240], 2 * at[960] - at[480]
                best = (4 * w - u) / 3
                if abs(best - want) > mp.mpf('1e-6') * want:
                    v.level, v.reason = 'no', 'Parseval\'s equation does not hold for these coefficients'
                else:
                    v.level, v.second = 'twice', 'Parseval\'s equation, with 960 terms and an estimate of the rest'
        except (TimeUp,) + FAIL:
            pass
        return v


def describe(p, a, v):
    d = p.data
    out = dict(noun='Fourier series', found='Worked out', columns=['', ''])
    if a is not None:
        x, n = d['x'], d['n']
        w = sp.simplify(2 * sp.pi / (d['b'] - d['a']))
        s = written(a.value, n, w, x)
        N, V = sp.latex(n), a.value
        L = lambda e: sp.latex(e, ln_notation=True)
        out['statement'], out['tex'] = r'f(%s) \sim %s' % (sp.latex(x), s), s
        out['text'] = '; '.join(str(q).replace('**', '^') for q in V[:3]) + ''.join('; a_%s=%s; b_%s=%s' % (q[0], q[1], q[0], q[2]) for q in V[3:])
        out['more'] = [r'Mean $%s$, and for $%s \ge 1$%s: $a_{%s} = %s$, $b_{%s} = %s$, with $\omega = %s$.' % (
            L(V[0]), N, ''.join(r', $%s \ne %s$' % (N, q[0]) for q in V[3:]), N, L(V[1]), N, L(V[2]), L(w))]
        out['more'] += [r'$a_{%s} = %s$, $b_{%s} = %s$.' % (q[0], L(q[1]), q[0], L(q[2])) for q in V[3:]]
        free = sorted({sp.Abs(q) for q in coefficients(p)['free']}, key=str)
        if free:
            out['more'].append('For $%s$ equal to a whole number the formulas have no value; give the letter a number then.' % '$ or $'.join(L(sp.simplify(q)) for q in free))
        out['more'].append('Where $f$ is continuous the sum is $f(%s)$. At a jump it is the mean of the two sides, also where one period meets the next.' % sp.latex(x))
    out['check'] = 'The mean and the coefficients for ten values of %s were compared with integrals worked out numerically.' % d['n'] + (' Checked a second time by %s.' % v.second if v and v.level == 'twice' and v.second else '')
    return out


TYPE = register(ProblemType('fourierseries', read, show, Checker, ['closed']))
