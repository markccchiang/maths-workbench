"""Differential equations and systems without a formula, calculated from their starting values.

Two methods that share no code but the equation: Dormand and Prince's pair of orders 5 and 4, and extrapolation of the midpoint
rule (Gragg, Bulirsch and Stoer). Only the stretch on which they agree to AGREE is reported. A solution that runs away in
finite time is followed until shortly before that point.
"""
import math

import mpmath as mp
import sympy as sp

from .clock import TimeUp, limit
from .fns import to_sympy
from .numeric import CannotEvaluate, build

REACH = 10                    # how far from the starting point, unless the problem says
AGREE = 1e-7
POINTS = 2000


class Cannot(Exception):
    """str(e) is meant for the user."""


class Stop(Exception):
    """The solution cannot be followed past this point: .args = (t, why)."""


def first_order(p):
    """(names, slopes as a function of t and the list y, t0, y0)."""
    d = p.data
    x = d['x']
    single = p.type == 'ode'
    eqs = [to_sympy(d['eq'])] if single else [to_sympy(e) for e in d['eqs']]
    Y, fs = ([d['Y']], [d['f']]) if single else (d['Y'], d['fs'])
    ics = [(0, *q) for q in d['ics']] if single else d['ics']
    letters = {c.lhs: c.rhs for c in p.conditions if isinstance(c, sp.Eq) and c.lhs in p.letters and c.rhs.is_number}
    letters.update({c.rhs: c.lhs for c in p.conditions if isinstance(c, sp.Eq) and c.rhs in p.letters and c.lhs.is_number})
    free = [str(s) for s in p.letters if s not in letters]
    if free:
        raise Cannot('with numbers for %s it could be calculated; add them after for, as in  for %s=2' % (' and '.join(free), free[0]))
    low = [(i, k) for i, Ys in enumerate(Y) for k in range(len(Ys) - 1)]
    given = {(i, k): (to_sympy(a), to_sympy(v).subs(letters)) for i, k, a, v in ics}
    starts = {sp.simplify(a.subs(letters)) for a, _ in given.values()}
    if set(given) != set(low) or len(ics) != len(low) or len(starts) != 1:
        raise Cannot('with starting values for %s at one point it could be calculated' % ', '.join(fs[i] + "'" * k for i, k in low))
    tops = [Ys[-1] for Ys in Y]
    try:
        with limit(5):
            S = sp.solve([e.subs(letters) for e in eqs], tops, dict=True)
    except (TimeUp, Exception):
        S = []
    if len(S) != 1 or set(S[0]) != set(tops):
        raise Cannot('the highest derivatives could not be found from the equations')
    args = [x] + [Y[i][k] for i, k in low]
    exact = [S[0][t] for t in tops]
    if any(e.free_symbols - set(args) for e in exact):
        raise Cannot('the equations hold other unknowns')
    where = {q: j for j, q in enumerate(low)}
    try:
        fast = sp.lambdify(args, exact, modules='math')
        fast(*[0.37 + 0.11 * i for i in range(len(args))])
        top = lambda t, y: fast(t, *y)
    except (NameError, TypeError):                        # a function Python's own library does not have
        slow = [build(e) for e in exact]

        def top(t, y):
            v = dict(zip(args, map(mp.mpf, [t] + list(y))))
            out = [complex(f(v)) for f in slow]
            if any(abs(z.imag) > 1e-12 * (1 + abs(z)) for z in out):
                raise ValueError('not real')
            return [z.real for z in out]
    except (ValueError, ZeroDivisionError, OverflowError):
        top = lambda t, y: fast(t, *y)

    def slopes(t, y):
        z = top(t, y)
        out = [z[i] if k + 2 == len(Y[i]) else y[where[(i, k + 1)]] for i, k in low]
        if not all(isinstance(q, (int, float)) and math.isfinite(q) for q in out):
            raise ValueError('not finite')
        return out
    try:
        t0, y0 = float(starts.pop()), [float(given[q][1]) for q in low]
    except TypeError:
        raise Cannot('the starting values must be real numbers')
    return fs, [where[(i, 0)] for i in range(len(fs))], slopes, t0, y0


BAD = (ValueError, ZeroDivisionError, OverflowError)
A = ((), (1 / 5,), (3 / 40, 9 / 40), (44 / 45, -56 / 15, 32 / 9), (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
     (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656), (35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84))
E5 = (71 / 57600, 0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40)
NODES = (0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1)


def kind(f, t, y, other='steep'):
    """Does the solution reach infinity right here? Then y/y' , the time it has left, is tiny. e^t is large but has time left."""
    i = max(range(len(y)), key=lambda j: abs(y[j]))
    try:
        slope = abs(f(t, y)[i])
    except BAD:
        return other
    return 'infinite' if abs(y[i]) > 1e4 and abs(y[i]) < 1e-3 * slope else other


def runge(f, t, y, end, h, tol=1e-12, size=None):
    """From t to end: (y, last step). size: how large each unknown gets, so that a small one is followed as well as a large one."""
    size = size or [1] * len(y)
    way = 1 if end > t else -1
    h = min(abs(h), abs(end - t))
    while (end - t) * way > 1e-14 * max(1, abs(end)):
        h = min(h, abs(end - t))
        if h < 1e-11 * max(1, abs(t)) and h < abs(end - t):
            raise Stop(t, kind(f, t, y))
        try:
            K = []
            for a, c in zip(A, NODES):
                K.append(f(t + c * h * way, [v + way * h * sum(q * k[i] for q, k in zip(a, K)) for i, v in enumerate(y)]))
            new = [v + way * h * sum(q * k[i] for q, k in zip(A[6], K)) for i, v in enumerate(y)]
            err = max(abs(h * sum(q * k[i] for q, k in zip(E5, K))) / (tol * (size[i] + max(abs(v), abs(w)))) for i, (v, w) in enumerate(zip(y, new)))
        except BAD:
            h /= 4
            continue
        if max(map(abs, new)) > 1e9:
            raise Stop(t, kind(f, t, y, 'large'))
        if err <= 1:
            t, y = t + way * h, new
        h *= min(4, max(0.2, 0.9 * (err or 1e-10) ** -0.2))
    return y, h


def extrapolated(f, t, y, end, depth=0, size=None):
    """From t to end by the midpoint rule with 2, 4, 6, ... steps, extrapolated to steps of length 0."""
    if depth > 26:
        raise Stop(t, 'steep')
    H, rows = end - t, []
    size = size or [1] * len(y)
    try:
        for j in range(1, 10):
            n, g = 2 * j, (end - t) / (2 * j)
            a, b = y, [v + g * k for v, k in zip(y, f(t, y))]
            for m in range(1, n):
                a, b = b, [u + 2 * g * k for u, k in zip(a, f(t + m * g, b))]
            row = [[(u + v + g * k) / 2 for u, v, k in zip(a, b, f(end, b))]]
            for k in range(1, j):
                q = (n / (2 * (j - k))) ** 2
                row.append([u + (u - v) / (q - 1) for u, v in zip(row[k - 1], rows[-1][k - 1])])
            rows.append(row)
            if j > 3 and max(abs(u - v) / (s + abs(u)) for u, v, s in zip(row[-1], row[-2], size)) < 1e-13:
                return row[-1]
    except BAD:
        pass
    mid = t + H / 2
    return extrapolated(f, mid, extrapolated(f, t, y, mid, depth + 1, size), end, depth + 1, size)


def follow(f, t0, y0, end, n, size=None):
    """[y] at n + 1 equal distances, and where it had to stop: (values, (t, why) or None)."""
    out, h = [y0], abs(end - t0) / n / 4
    for i in range(1, n + 1):
        a, b = t0 + (end - t0) * (i - 1) / n, t0 + (end - t0) * i / n
        try:
            y, h = runge(f, a, out[-1], b, h, size=size)
        except Stop as e:
            return out, e.args
        out.append(y)
    return out, None


def power_series(p, t0, N=14):
    """Where an equation has no value at its starting point, as y'' + 2y'/x + y^3 = 0 at x = 0, the solution may still start there
    as a power series. Returns a function: (point close to t0 towards the target, values there). Cannot, if the series does not
    exist or the starting values do not fix it. The terms are found one by one, from Taylor coefficients worked out with 60 digits."""
    d = p.data
    if p.type != 'ode':
        raise Cannot('the equations have no value at the starting point')
    x, n, Y = d['x'], d['n'], d['Y']
    letters = {c.lhs: c.rhs for c in p.conditions if isinstance(c, sp.Eq)}
    num = sp.numer(sp.together(to_sympy(d['eq']).subs(letters)))
    no = Cannot('the equation has no value at the starting point, and no power series was found that starts there')
    unique = Cannot('the starting values do not fix the solution, because the equation has no value there')
    try:
        F, D = build(num), [build(sp.diff(num, Yk)) for Yk in Y]
        with mp.workdps(60):
            tiny = mp.mpf(10)**-25
            start = {k: mp.mpmathify(sp.N(to_sympy(v).subs(letters), 60)) for k, _, v in d['ics']}
            at = mp.mpmathify(sp.N(to_sympy(d['ics'][0][1]).subs(letters), 60))
            a = [start[k] / mp.factorial(k) for k in range(n)]

            def put(G, a):
                """G as a function of u = x - x0 for the series a."""
                return lambda u: G({x: at + u, **{Yk: mp.fsum(c * mp.ff(j, i) * u**(j - i) for j, c in enumerate(a) if j >= i) for i, Yk in enumerate(Y)}})

            def order(G, most=5):
                c = mp.taylor(put(G, a), 0, most)
                return next((j for j, z in enumerate(c) if abs(z) > tiny), 99)
            for k in range(n, N):
                m = min(order(G) + k - i for i, G in enumerate(D))              # where the new term enters first
                if m > k + 5:
                    raise no
                c0, c1 = (mp.taylor(put(F, a + [mp.mpf(q)]), 0, m) for q in (0, 1))
                if any(abs(z) > tiny for z in c0[:m]):
                    raise no
                slope = c1[m] - c0[m]
                if abs(slope) < tiny:
                    raise unique if abs(c0[m]) < tiny else no
                a.append(-c0[m] / slope)
                if abs(mp.im(a[-1])) > tiny:
                    raise no
    except (CannotEvaluate,) + BAD + (TypeError, mp.mp.NoConvergence):
        raise no
    a = [float(mp.re(z)) for z in a]

    def near(target):
        way, big = (1 if target > t0 else -1), max(abs(target - t0), 1e-3)
        h = min(0.1, big / 20)
        while h > 1e-4 and max(abs(a[j]) * h**j for j in range(N - 4, N)) > 1e-17:
            h *= .8
        s = way * h
        return t0 + s, [sum(a[j] * math.perm(j, k) * s**(j - k) for j in range(k, N)) for k in range(n)]
    return near


def solve(p, seconds=14):
    """dict(plot data, words) or Cannot."""
    from .types.plot import pieces, window
    fs, at, f, t0, y0 = first_order(p)
    span = p.data.get('span')
    a, b = span or (None, None)
    end = t0 + REACH if b is None else b
    begin = t0 if a is None else min(a, t0)
    if end <= t0 and begin >= t0:
        raise Cannot('the range must reach past the starting point')
    try:
        with limit(seconds):
            begins = None
            try:
                f(t0, y0)
            except BAD:
                begins = power_series(p, t0)                    # x y'' + y' + ... = 0 from x = 0
            sides, stops, short = [], [], False
            for target in ([begin] if begin < t0 else []) + ([end] if end > t0 else []):
                home = (t0, y0)
                if begins:
                    t0, y0 = begins(target)
                V, stop = follow(f, t0, y0, target, POINTS)
                big = next((i for i, v in enumerate(V) if max(map(abs, v)) > 1000 * (1 + max(map(abs, y0)))), None)
                if span is None and big and (stop is None or stop[1] == 'large'):      # nothing could be seen in the plot
                    target, stop, short = t0 + (target - t0) * big / POINTS, None, True
                    V, stop = follow(f, t0, y0, target, POINTS)
                if stop:
                    stops.append(stop)
                    target = t0 + (stop[0] - t0) * 0.97
                    if abs(target - t0) < 1e-6:
                        raise Cannot('the solution cannot be followed from its starting point')
                    V, again = follow(f, t0, y0, target, POINTS)
                    if again:
                        raise Cannot('the solution changes too fast to be followed')
                good, y = 0, y0
                size = [max(abs(v[i]) for v in V) or 1 for i in range(len(y0))]
                if min(size) < 1e-2:                      # an unknown that stays small: again, with steps fit for it
                    V, again = follow(f, t0, y0, target, POINTS, [min(1, s) for s in size])
                    if again:
                        raise Cannot('the solution changes too fast to be followed')
                worst = 0.0
                for k in range(1, 21):                    # the second method, at twenty points
                    u, v = t0 + (target - t0) * (k - 1) / 20, t0 + (target - t0) * k / 20
                    try:
                        y = extrapolated(f, u, y, v, size=[min(1, s) for s in size])
                    except (Stop, RecursionError):
                        break
                    gap = max(abs(q - w) / s for q, w, s in zip(y, V[k * POINTS // 20], size))
                    if gap > AGREE:
                        break
                    good, worst = k, max(worst, gap)
                if good == 0:
                    raise Cannot('two methods gave different numbers')
                m = good * POINTS // 20
                sides.append(([home[0] if i == 0 else t0 + (target - t0) * i / POINTS for i in range(m + 1)], [home[1]] + V[1:m + 1], good < 20, worst))
                t0, y0 = home
    except TimeUp:
        raise Cannot('the calculation took too long')
    T = [t for ts, _, _, _ in sides[:1] for t in ts] if len(sides) == 1 else sides[0][0][:0:-1] + sides[1][0]
    V = sides[0][1] if len(sides) == 1 else sides[0][1][:0:-1] + sides[1][1]
    if T[0] > T[-1]:
        T, V = T[::-1], V[::-1]
    series = [(T, [v[i] for v in V]) for i in at]
    lo, hi = window(series)
    var = sp.latex(p.data['x'])
    names = ['%s\\left(%s\\right)' % (q, var) for q in fs]
    rows = [T[round(k * (len(T) - 1) / 10)] for k in range(11)]
    look = dict(zip(T, V))
    plot = dict(x=[T[0], T[-1]], y=[lo, hi], var=var, series=[dict(label=n, plain='%s(%s)' % (q, p.data['x']), runs=pieces(ts, ys, lo, hi)) for n, q, (ts, ys) in zip(names, fs, series)],
                table=[[float('%.6g' % t)] + [float('%.6g' % look[t][i]) for i in at] for t in rows], open=True)
    digits = max(6, min(10, int(-math.log10(max(s[3] for s in sides) or 1e-10))))
    g = lambda z: '%.6g' % z
    says = ['Calculated from the starting values, from %s = %s to %s, by two different methods (Runge–Kutta, and extrapolation of the midpoint rule). They agree to about %d digits.' % (
        p.data['x'], g(T[0]), g(T[-1]), digits)]
    if begins:
        says.append('The equation has no value at %s = %s, so the first short stretch comes from a power series.' % (p.data['x'], g(t0)))
    for t, why in stops:
        says.append('The solution %s near %s = %s, so it is shown up to shortly before.' % ('reaches infinity' if why == 'infinite' else 'passes 10⁹' if why == 'large' else
                                                                                          'cannot be followed past a point', p.data['x'], '%.5g' % t))
    if any(s[2] for s in sides):
        says.append('Beyond this range the two methods no longer agree: small errors grow too fast.')
    if short:
        says.append('It grows fast, so only its start is shown. For more add, for example, for 0<%s<%.2g.' % (p.data['x'], 2 * T[-1] if T[-1] > 0 else 20))
    elif span is None and not stops and not any(s[2] for s in sides):
        says.append('For another range add, for example, for 0<%s<20.' % p.data['x'])
    return dict(plot=plot, words=says)


def span(cs, X):
    """Conditions on the variable alone, such as 0 < t < 20, taken out: (the others, (from, to) or None)."""
    rest, lo, hi = [], None, None
    for c in cs:
        if c.free_symbols == {X} and X in (c.lhs, c.rhs) and not isinstance(c, (sp.Eq, sp.Ne)):
            other = c.rhs if c.lhs == X else c.lhs
            if other.is_number and other.is_real:
                if (c.lhs == X) == isinstance(c, (sp.Lt, sp.Le)):
                    hi = float(other)
                else:
                    lo = float(other)
                continue
        rest.append(c)
    return rest, (lo, hi) if (lo, hi) != (None, None) else None


def ready(p):
    """How many seconds to look for a formula, when every starting value is there: less for a nonlinear equation. None otherwise."""
    d = p.data
    Y = [d['Y']] if p.type == 'ode' else d['Y']
    eqs = [d['eq']] if p.type == 'ode' else d['eqs']
    S = [y for Ys in Y for y in Ys]
    try:
        return None if len(d['ics']) != len(S) - len(Y) else 12 if any(sp.diff(e, a, b) != 0 for e in eqs for a in S for b in S) else 20
    except Exception:
        return None
