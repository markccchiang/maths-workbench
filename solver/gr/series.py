"""Numbers for sums: finite ones added directly, infinite ones only after a convergence test."""
import mpmath as mp
from mpmath.libmp import NoConvergence
import sympy as sp

from .numeric import CannotEvaluate, build

DPS = 30
LONG = 20000                     # longest finite sum added term by term


class Diverges(Exception):
    pass


class Unsure(Exception):
    pass


def _terms(f, k, v):
    F, env = build(f), dict(v or {})

    def g(n):
        env[k] = n if isinstance(n, mp.mpc) else mp.mpf(n)
        y = mp.mpmathify(F(env))
        if isinstance(y, mp.mpc) and abs(y.imag) <= mp.mpf(10)**(8 - mp.mp.dps) * max(1, abs(y.real)):
            y = y.real
        return y
    return g


def _bound(e, v):
    if e in (sp.oo, -sp.oo):
        return e
    y = build(sp.sympify(e))(v or {})
    if isinstance(y, mp.mpc):
        raise CannotEvaluate('complex limit')
    if abs(y - mp.nint(y)) > 1e-20:
        raise CannotEvaluate('the limits of a sum must be whole numbers')
    return int(mp.nint(y))


def kind(g, a):
    """How the terms behave far out: 'fast', 'alternating' or 'slow', after checking that they tend to zero."""
    m = {}
    for j in range(1, 7):
        n = a + 10**j
        y = g(n)
        if not mp.isfinite(y):
            raise Diverges('the term at %d is not finite' % n)
        m[j] = abs(y)
    if m[6] == 0 and m[5] == 0:
        return 'fast'
    top = [max(abs(g(a + 10**j + i)) for i in range(40)) for j in (3, 4, 5, 6)]
    if top[3] > mp.mpf('1e-3') * max(1, m[1]) and top[3] >= top[2] * mp.mpf('0.99'):
        raise Diverges('the terms do not tend to zero')
    if m[3] < mp.mpf(10)**-40 * max(1, m[1]) or m[2] and m[3] < m[2] * mp.mpf(10)**-12:
        return 'fast'
    N = a + 10**6
    s = [mp.sign(mp.re(g(N + i))) for i in range(4)]
    if all(s[i] == -s[i + 1] != 0 for i in range(3)) and m[6] < m[5] < m[4]:
        return 'alternating'
    rate = []
    for M in (a + 10**5, a + 10**6):
        p, q = abs(g(M)), abs(g(2 * M))
        rate.append(mp.log(p / q, 2) if p and q else mp.inf)
    far = [mp.sign(mp.re(g(N + i))) for i in (7, 23, 61, 150, 400, 1000)]       # sin(k/10)/k keeps its sign for many terms
    same = s[0] == s[1] == s[2] == s[3] != 0 and all(z == s[0] for z in far)
    if same and min(rate) > 1.15:
        return 'slow'
    if same and max(rate) < 1.03:
        raise Diverges('the terms fall off too slowly for the sum to converge')
    if not same:                                     # irregular signs, as in sin(n x)/n: look at the size of the waves
        if top[3] < top[2] < top[1] < top[0] and top[0] / top[3] > 50:
            return 'wave'
    raise Unsure('the terms fall off too slowly to be sure the sum converges')


def total(f, k, a, b, v=None, method=None):
    """(value, error estimate) of sum f for k from a to b, with the letters given numbers in v."""
    with mp.workdps(DPS):
        g = _terms(f, k, v)
        a, b = _bound(a, v), _bound(b, v)
        if b == -sp.oo:
            raise CannotEvaluate('a sum that ends at minus infinity')
        if a == -sp.oo:                               # from minus infinity: the terms from 0 up and from -1 down
            if b != sp.oo:
                raise CannotEvaluate('a sum from minus infinity must go to infinity')
            y1, e1 = total(f, k, 0, sp.oo, v, method)
            y2, e2 = total(f.subs(k, -k), k, 1, sp.oo, v, method)
            return y1 + y2, e1 + e2
        if b != sp.oo:
            if b - a > LONG:
                raise Unsure('a very long sum')
            if b < a:
                return mp.mpf(0), mp.mpf(0)
            y = mp.fsum(g(n) for n in range(a, b + 1))
            if not mp.isfinite(y):
                raise Diverges('a term is not finite')
            return y, abs(y) * mp.mpf(10)**(5 - DPS)
        for n in range(a, a + 60):
            if not mp.isfinite(g(n)):
                raise Diverges('the term at %d is not finite' % n)
        how = kind(g, a)
        if method == 'direct' or how == 'fast' and method is None:
            return direct(g, a)
        if how == 'slow' and method is None:
            y = levin_u(g, a)
            if y is None:
                y = tail(g, a)
                y = with_logs(g, a) if y is None else (y, abs(y) * mp.mpf(10)**(8 - DPS))
            if y is not None:
                return y
        if method is None:
            method = 'r+s' if how in ('alternating', 'wave') else 'r+s+e'
        for m in (method, 'levin') if how != 'wave' else (method,):
            y = careful(g, a, m)
            if y is not None:
                return y, abs(y) * mp.mpf(10)**(8 - DPS)
        raise Unsure('the sum could not be added up accurately')


def levin_u(g, a, orders=(22, 27, 32)):
    """(value, error) by Levin's u-transformation, or None: for terms n^(-s) (c0 + c1/n + ...) with any s > 1, 3/2 included.

    The transform loses about one digit per term, so it works with more digits. It is trusted only when three orders,
    taken from two starting points, agree; with logarithms in the terms they do not."""
    with mp.workdps(DPS + 3 * orders[-1]):
        t = [g(a + i) for i in range(orders[-1] + 8)]
        if any(not q or not mp.isfinite(q) for q in t):
            return None

        def at(n, m):
            s, up, down = mp.fsum(t[:m]), mp.mpf(0), mp.mpf(0)
            for j in range(n + 1):
                s += t[m + j]
                w = (-1)**j * mp.binomial(n, j) * mp.mpf(j + m + 1)**(n - 1) / ((j + m + 1) * t[m + j])
                up, down = up + w * s, down + w
            return up / down if down else mp.nan
        Y = [at(orders[0], 0), at(orders[1], 0), at(orders[2], 0), at(orders[1], 7)]
    best = Y[2]
    if not all(mp.isfinite(y) for y in Y):
        return None
    e = max(abs(y - best) for y in Y[1:])
    if e > mp.mpf(10)**-15 * abs(best) or abs(Y[0] - best) > mp.mpf(10)**-12 * abs(best):
        return None
    return +best, max(e, abs(best) * mp.mpf(10)**(8 - DPS))


def by_halves(g, a, top=13):
    """Richardson's method on the sums of 2^j terms when the terms fall off as n^(-s), 2s a whole number: the rest of
    the sum then goes as N^(1-s), N^(-s), .... None when it does not settle."""
    N = 10**6
    s = mp.nint(2 * mp.log(abs(g(a + N) / g(a + 2 * N)), 2)) / 2
    if s <= 1 or abs(mp.log(abs(g(a + N) / g(a + 2 * N)), 2) - s) > mp.mpf('1e-4'):
        return None
    with mp.workdps(DPS + 25):
        T, total_, n = [], mp.mpf(0), 0
        for j in range(3, top + 1):
            while n < 2**j:
                total_ += g(a + n)
                n += 1
            T.append(total_)
        ends = []
        for i in range(len(T) - 1):
            w = mp.mpf(2)**(s - 1 + i)
            T = [(w * T[j + 1] - T[j]) / (w - 1) for j in range(len(T) - 1)]
            ends.append(T[-1])
    return +ends[-1] if abs(ends[-1] - ends[-2]) <= mp.mpf(10)**-15 * abs(ends[-1]) else None


def with_logs(g, a, top=14):
    """(value, error) for terms n^(-s) (polynomial in ln n) (1 + c/n + ...), 2s a whole number, or None.

    The sums of N = 2^j terms miss N^(1-s-i) (polynomial in ln N). Richardson's step for an exponent removes one power of
    the logarithm each time it is repeated. s and the degree m are not known: the pair is taken that settles best, and it
    must settle in two places."""
    with mp.workdps(DPS + 30):
        T, run, n = [], mp.mpf(0), 0
        for j in range(2, top + 1):
            while n < 2**j:
                run += g(a + n)
                n += 1
            T.append(run)
        if not all(mp.isfinite(t) for t in T):
            return None

        def settle(s, m, T):
            last = []
            for i in range(len(T) - 1):
                w = mp.mpf(2)**(s - 1 + i // (m + 1))
                T = [(w * T[j + 1] - T[j]) / (w - 1) for j in range(len(T) - 1)]
                last.append(T[-1])
            return last[-1], max(abs(last[-1] - last[-2]), abs(last[-1] - last[-3]))
        N = 10**6
        r = mp.re(mp.log(abs(g(a + N) / g(a + 2 * N)), 2))     # s less a little for the logarithms
        best = None
        for s2 in range(int(mp.ceil(2 * r - mp.mpf('0.05'))), int(mp.ceil(2 * r - mp.mpf('0.05'))) + 2):
            for m in (1, 2, 3, 4):
                if s2 > 2:
                    y, e = settle(mp.mpf(s2) / 2, m, T)
                    z, e2 = settle(mp.mpf(s2) / 2, m, T[:-1])
                    e = max(e, abs(y - z))
                    if best is None or e < best[1]:
                        best = y, e
    if best is None or best[1] > mp.mpf(10)**-13 * abs(best[0]):
        return None
    return +best[0], max(best[1], abs(best[0]) * mp.mpf(10)**(8 - DPS))


def tail(g, a, first=48, circle=96, terms=22):
    """Euler-Maclaurin: terms up to N, then the integral and derivatives at N. The derivatives come from values on a circle
    around N, so the terms must make sense for complex numbers. None when they do not, or when two choices of N disagree."""
    def once(N):
        s = mp.fsum(g(n) for n in range(a, N)) + g(N) / 2
        h = lambda u: g(N * mp.exp(u)) * N * mp.exp(u)
        y, e = mp.quad(h, [0, 4, 12, 40, 160, 400], error=True, maxdegree=8)
        R = mp.mpf(N - a) / 2 if a > 0 else mp.mpf(N) / 2
        pts = [mp.expjpi(mp.mpf(2 * j) / circle) for j in range(circle)]
        v = [g(N + R * z) for z in pts]
        for j in range(1, terms + 1):
            q = 2 * j - 1
            s -= mp.bernoulli(2 * j) / (2 * j) * mp.re(mp.fsum(v[i] * pts[-(i * q) % circle] for i in range(circle))) / circle / R**q
        return s + y, e
    try:
        with mp.workdps(DPS + 10):
            (y, e), (z, _) = once(a + first), once(a + first + 17)
            if not mp.isfinite(y) or abs(mp.im(y)) > 0 or abs(y - z) > mp.mpf(10)**-14 * abs(y):
                return None
        return +y
    except (TypeError, ValueError, ZeroDivisionError, OverflowError, NoConvergence, CannotEvaluate):
        return None


def careful(g, a, method):
    """nsum that says when it did not reach full accuracy."""
    try:
        y = mp.nsum(g, [a, mp.inf], method=method, strict=True)
    except (NoConvergence, ZeroDivisionError, ValueError):
        return None
    return y if mp.isfinite(y) else None


def direct(g, a):
    """Add terms until they are negligible; only for terms that fall off fast."""
    s, small = mp.mpf(0), 0
    for n in range(a, a + 200000):
        t = g(n)
        s += t
        small = small + 1 if abs(t) < mp.mpf(10)**(-DPS - 2) * max(abs(s), mp.mpf(10)**-30) else 0
        if small >= 8:
            return s, abs(s) * mp.mpf(10)**(4 - DPS)
    raise Unsure('the terms fall off too slowly')


def again(f, k, a, b, v=None):
    """A second, differently computed value, or None when no other method fits."""
    with mp.workdps(DPS + 10):
        g = _terms(f, k, v)
        if a == -sp.oo:
            y1, y2 = again(f, k, 0, b, v), again(f.subs(k, -k), k, 1, b, v)
            return None if y1 is None or y2 is None else y1 + y2
        a, b = _bound(a, v), _bound(b, v)
        if b != sp.oo:
            return mp.fsum(g(n) for n in range(b, a - 1, -1))            # added the other way round, more digits
        how = kind(g, a)
        if how == 'wave':
            return None                                   # no second method works for these
        if how == 'fast':
            y = careful(g, a, 'levin')
            return y if y is not None else direct(g, a)[0]
        if how != 'slow':
            return careful(g, a, 'levin')
        y = by_halves(g, a)
        if y is None and levin_u(g, a):                        # total() used another method, so this one is a second opinion
            y = tail(g, a)
        if y is None and tail(g, a) is not None:
            y = (with_logs(g, a) or (None,))[0]
        if y is not None:
            return y
        if isinstance(g(a + mp.mpf('0.5')), mp.mpc):
            return careful(g, a, 'levin')
        return careful(g, a, 'euler-maclaurin')
