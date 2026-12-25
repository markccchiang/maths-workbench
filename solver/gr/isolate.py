"""Is a real solution missing? A second search that shares nothing with gr/roots.py: Arb's ball arithmetic gives an interval that
surely holds every value of f on a stretch of x. Where it does not hold 0 there is no solution; the rest is halved again and again.
"""
import time

import mpmath as mp
import sympy as sp
from flint import acb, arb, ctx

from .numeric import build as number
from .second import NotCovered, build

REACH = 50
NARROW = 1e-6


def plainer(f, x):
    """Abs, sign and powers in forms the ball arithmetic has."""
    f = f.replace(sp.Abs, lambda u: sp.Pow(sp.Pow(u, 2, evaluate=False), sp.Rational(1, 2), evaluate=False))
    if f.has(sp.sign, sp.Max, sp.Min, sp.floor, sp.ceiling, sp.Heaviside, sp.Piecewise):
        raise NotCovered('a function with jumps')
    return f


def zones(f, x, env, roots):
    """Stretches around known solutions that surely hold no other: where f and its first m-1 derivatives are 0 at r and the m-th
    has no zero close by, f has at most m zeros there, all of them r. For flat ones, as tan x = sin x at 0."""
    out, D, B, N = [], [plainer(f, x)], [], []
    for r in roots[:60]:
        for m in range(1, 7):
            while len(D) <= m:
                D.append(sp.diff(D[-1], x))
            while len(N) <= m:
                N.append(number(D[len(N)]))
            with mp.workdps(40):
                y = abs(mp.mpmathify(N[m]({**env, x: r})))
            if y > mp.mpf('1e-9'):
                break
        else:
            continue
        while len(B) <= m:
            B.append(build(D[len(B)], x, env))
        for w in (.1, .03, .01, .001):
            y = B[m](acb(arb(float(r), w)), False)
            if y.is_finite() and not y.real.contains(0):
                out.append((float(r) - w * .99, float(r) + w * .99))
                break
    return out


def stretches(f, x, env, seconds=3, lo=-REACH, hi=REACH, safe=()):
    """The stretches of x, each very short, in which a solution could not be ruled out. None: not finished."""
    end = time.monotonic() + seconds
    before, ctx.prec = ctx.prec, 80
    try:
        F = build(plainer(f, x), x, env)
        left = [(lo + i, lo + i + 1) for i in range(hi - lo)]
        out, n = [], 0
        while left:
            a, b = left.pop()
            if any(s <= a and b <= e for s, e in safe):
                continue
            n += 1
            if n % 64 == 0 and time.monotonic() > end:
                return None
            try:
                y = F(acb(arb((a + b) / 2, (b - a) / 2 * 1.0000001)), False)
                if y.is_finite() and (not y.real.contains(0) or not y.imag.contains(0)):
                    continue
            except (ValueError, ZeroDivisionError, OverflowError):
                pass
            if b - a < NARROW * max(1, abs(a)):
                out.append((a, b))
                if len(out) > 4000:
                    return None
            else:
                m = a + (b - a) * 0.4987                        # not the middle: solutions like 1/2 stay inside a stretch
                left += [(a, m), (m, b)]
    finally:
        ctx.prec = before
    joined = []
    for a, b in sorted(out):
        if joined and a - joined[-1][1] < 10 * NARROW * max(1, abs(a)):
            joined[-1][1] = b
        else:
            joined.append([a, b])
    return joined


def crowded(f, x, env, lines, seconds=6, most=12):
    """The same for solutions without end that crowd together, such as 1/(pi n) near 0: the line between -50 and 50 is cut into cells,
    and only cells with few of the known solutions are searched. ('all', None), ('lost', number) or ('', None), and how much was searched."""
    end = time.monotonic() + seconds
    f = plainer(f, x)
    cells, todo = [], [(-REACH + 5 * k, -REACH + 5 * k + 5) for k in range(2 * REACH // 5)]
    while todo:
        a, b = todo.pop()
        N = sum(l.count(a, b) for l in lines)
        if b - a > .02 and N > most and all(sum(l.count(s, e) for l in lines) > most for s, e in ((a, a + .02), (b - .02, b))):      # crowded at both ends, so all the way
            continue
        if N > 2 * most:
            if b - a > .02:
                todo += [(a, (a + b) / 2), ((a + b) / 2, b)]
            continue
        M = {mp.nstr(z, 12) for l in lines for z in l.members(a - 1e-9, b + 1e-9, most + 3)}
        if len(M) <= most:
            cells.append((a, b))
        elif b - a > .02:
            todo += [(a, (a + b) / 2), ((a + b) / 2, b)]
    F, sure = number(f), True
    before, ctx.prec = ctx.prec, 80
    try:
        G = build(f, x, env)
        for a, b in cells:
            left = [(a, b)]
            while left:
                a, b = left.pop()
                if time.monotonic() > end:
                    return '', None, 0
                try:
                    y = G(acb(arb((a + b) / 2, (b - a) / 2 * 1.0000001)), False)
                    if y.is_finite() and (not y.real.contains(0) or not y.imag.contains(0)):
                        continue
                except (ValueError, ZeroDivisionError, OverflowError):
                    pass
                m = a + (b - a) * 0.4987
                if b - a > 1e-5 * max(abs(m), .02):
                    left += [(a, m), (m, b)]
                elif not any(l.near(mp.mpf(m), 500 * (b - a)) for l in lines):           # wide, for solutions where f only touches 0
                    kind = nature(F, x, env, mp.mpf(a), mp.mpf(b))
                    if kind == 'solution':
                        return 'lost', m, 0
                    sure = sure and kind == 'none'
    finally:
        ctx.prec = before
    return ('all' if sure and cells else ''), None, sum(b - a for a, b in cells)


def compare(f, x, env, known, roots=(), reach=REACH, safe=()):
    """('all', None): every stretch left holds a known solution, or no solution at all. ('lost', number): one is missing.
    ('', None): cannot say. `known(r, tol)` tells whether a solution lies within tol of r."""
    try:
        S = stretches(f, x, env, lo=-reach, hi=reach, safe=safe)
    except (NotCovered, TypeError, ValueError, AttributeError):
        return '', None
    if S is None and roots:
        try:
            S = stretches(f, x, env, safe=list(safe) + zones(f, x, env, roots), lo=-reach, hi=reach)
        except Exception:
            S = None
    if S is None:
        return '', None
    F, sure = number(f), True
    for a, b in S:
        m = (mp.mpf(a) + mp.mpf(b)) / 2
        if known(m, (mp.mpf(b) - a) + 1e-5 * max(1, abs(m))):
            continue
        kind = nature(F, x, env, mp.mpf(a), mp.mpf(b))
        if kind == 'solution':
            return 'lost', m
        sure = sure and kind == 'none'
    return ('all' if sure else ''), None


def nature(F, x, env, a, b):
    """A short stretch left over: 'solution' where the sign really changes through 0, 'none' at a pole or where f stays away from 0."""
    with mp.workdps(40):
        def g(t):
            try:
                y = mp.mpmathify(F({**env, x: t}))
                return y if mp.isfinite(y) else None
            except Exception:
                return None
        w = b - a
        a, b = a - w, b + w
        near = [g(a + (b - a) * mp.mpf(k) / 24 * mp.mpf('0.99991')) for k in range(25)]
        if all(y is None or abs(mp.im(y)) > mp.mpf('1e-25') * abs(y) for y in near):
            return 'none'                                        # not real here
        real = [(k, mp.re(y)) for k, y in enumerate(near) if y is not None and abs(mp.im(y)) <= mp.mpf('1e-25') * abs(y)]
        size = min(abs(y) for _, y in real)
        far = [g(z) for z in (a - 1000 * w, b + 1000 * w)]
        far = [abs(y) for y in far if y is not None]
        for (i, p), (j, q) in zip(real, real[1:]):
            if j == i + 1 and (p > 0) != (q > 0):
                s, e = (a + (b - a) * mp.mpf(k) / 24 * mp.mpf('0.99991') for k in (i, j))
                for _ in range(90):
                    m = (s + e) / 2
                    y = g(m)
                    if y is None:
                        return 'none'
                    if (mp.re(y) > 0) == (p > 0):
                        s = m
                    else:
                        e = m
                y = g((s + e) / 2)
                return 'solution' if y is not None and abs(y) < mp.mpf('1e-15') * max(abs(p), abs(q), mp.mpf('1e-20')) else 'none'
        K = [k for k, _ in real]
        if K in (list(range(K[0], 25)), list(range(K[-1] + 1))) and len(K) < 25:      # real on one side only: x^2 ln x at 0
            s, e = (K[0], K[0] - 1) if K[0] else (K[-1], K[-1] + 1)
            s, e = (a + (b - a) * mp.mpf(k) / 24 * mp.mpf('0.99991') for k in (s, e))
            for _ in range(90):
                m = (s + e) / 2
                y = g(m)
                if y is None or abs(mp.im(y)) > mp.mpf('1e-25') * abs(y):
                    e = m
                else:
                    s = m
            c = mp.nint(e * 10**8) / 10**8
            y = g(c if abs(c - e) < mp.mpf('1e-15') else e)
            return 'none' if y is None or abs(y) > mp.mpf('1e-12') * max(size, mp.mpf('1e-20')) else 'solution'
        if far and size > max(far) * mp.mpf('0.3'):
            return 'none'                                        # a pole, or an edge or a hole: f does not shrink towards 0 here
        return 'unknown'
