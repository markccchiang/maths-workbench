"""Calculate a definite integral numerically, and say so when it diverges or cannot be trusted.

Finite parts use mpmath's tanh-sinh rule. Slowly decaying oscillating tails use a smooth cut-off at
T, 2T, 4T, ...: the cut-off error is then a sum of powers of T, which Wynn's epsilon rule removes.
"""
import mpmath as mp
import sympy as sp
from mpmath.libmp import NoConvergence

from .numeric import CannotEvaluate, build, fn, value


class Diverges(Exception):
    pass


class Unsure(Exception):
    """The integral may exist, but no reliable value was obtained."""


DPS = 20
WAVES = ('sin', 'cos', 'besselj', 'bessely', 'hankel1', 'hankel2', 'fresnels', 'fresnelc', 'FresS', 'FresC',
         'Si', 'Ci', 'AngerJ', 'WeberE', 'StruveH', 'LommelS1', 'LommelS2', 'KelvBer', 'KelvBei', 'tan', 'sec',
         'csc', 'cot', 'airyai', 'Hyp11', 'HypPFQ', 'lowergamma', 'uppergamma', 'expint', 'Ei', 'lerchphi', 'ParD')


def _small(z, scale=1):
    return abs(z) < mp.mpf(10)**(-mp.mp.dps + 8) * scale


def critical(f, x):
    """Subexpressions whose zeros may be singular points of f."""
    out = set()
    for n in sp.preorder_traversal(f):
        if not n.has(x):
            continue
        if n.is_Pow and n.base.has(x) and not (n.exp.is_Integer and n.exp > 0):
            out.add(n.base)
        elif isinstance(n, sp.Heaviside):                  # a jump
            out.add(n.args[0])
        elif isinstance(n, (sp.log, sp.Abs, sp.sign, sp.Ci, sp.Ei, sp.Chi, sp.bessely, sp.besselk, sp.atan2)):
            out.add(n.args[-1])
        elif isinstance(n, sp.li):
            out |= {n.args[0] - 1, n.args[0]}
        elif isinstance(n, (sp.tan, sp.sec)):
            out.add(sp.cos(n.args[0]))
        elif isinstance(n, (sp.cot, sp.csc)):
            out.add(sp.sin(n.args[0]))
        elif isinstance(n, (sp.coth, sp.csch)):
            out.add(sp.sinh(n.args[0]))
        elif isinstance(n, (sp.Max, sp.Min)) and len(n.args) == 2:
            out.add(n.args[0] - n.args[1])
        elif isinstance(n, (sp.asin, sp.acos, sp.atanh, sp.acosh, sp.elliptic_k, sp.elliptic_e)) and len(n.args) == 1:
            out |= {1 - n.args[0], 1 + n.args[0]}
        elif isinstance(n, sp.gamma) or isinstance(n, sp.polygamma):
            out.add(sp.sin(sp.pi * n.args[-1]) if not n.args[-1].is_positive else sp.Integer(1))
        elif isinstance(n, sp.floor):
            out.add(sp.sin(sp.pi * n.args[0]))
    return [h for h in out if h.has(x)]


def breaks(f, x, v, a, b, n=240):
    """Interior points where a critical subexpression vanishes."""
    pts = set()
    for h in critical(f, x):
        try:
            g = fn(h, x, v)
        except CannotEvaluate:
            continue

        def val(t):
            try:
                z = g(t)
                return z if mp.isfinite(z) else None
            except (ValueError, ZeroDivisionError, TypeError, OverflowError, NoConvergence):
                return None
        T = [a + (b - a) * mp.mpf(2 * i + 1) / (2 * n) for i in range(n)]
        Y = [val(t) for t in T]
        size = max([abs(y) for y in Y if y is not None] or [1]) or 1
        real = all(y is None or abs(mp.im(y)) < 1e-15 * size for y in Y)
        for i in range(n - 1):
            p, q = Y[i], Y[i + 1]
            if p is None or q is None:
                continue
            if real and mp.re(p) * mp.re(q) < 0:
                lo, hi = T[i], T[i + 1]
                for _ in range(90):
                    m = (lo + hi) / 2
                    w = val(m)
                    if w is None:
                        break
                    if mp.re(w) * mp.re(p) > 0:
                        lo = m
                    else:
                        hi = m
                w = val(lo)
                if w is not None and abs(w) < 1e-6 * size:      # a zero, not a jump
                    pts.add(_neat(lo))
            elif 0 < i and Y[i - 1] is not None and abs(p) < abs(Y[i - 1]) and abs(p) <= abs(q):
                lo, hi = T[i - 1], T[i + 1]                  # touches zero: find where the slope vanishes
                try:
                    dg = fn(sp.diff(h, x), x, v)
                    z0 = mp.re(dg(lo))
                    if z0 * mp.re(dg(hi)) < 0:
                        for _ in range(90):
                            m = (lo + hi) / 2
                            if mp.re(dg(m)) * z0 > 0:
                                lo = m
                            else:
                                hi = m
                    else:
                        continue
                except (CannotEvaluate, ValueError, ZeroDivisionError, TypeError, OverflowError):
                    continue
                w = val((lo + hi) / 2)
                if w is not None and abs(w) < 1e-9 * size:
                    pts.add(_neat((lo + hi) / 2))
    return sorted(p for p in pts if a < p < b)


def _neat(t):
    """Snap to a simple number when one is within rounding, so the rule starts exactly at the singular point."""
    for k in (1, mp.pi):
        for d in (1, 2, 3, 4, 5, 6, 8, 10, 12, 20, 100):
            r = mp.nint(t * d / k) * k / d
            if abs(r - t) < 1e-12 * max(1, abs(t)):
                return r
    return t


def slope(g, c, side):
    """Exponent p with |f| ~ distance**(-p) near the point c, or None."""
    P = []
    for e in (7, 9, 11):
        d = mp.mpf(10)**(-e) * max(1, abs(c))
        try:
            y1, y2 = abs(g(c + side * d)), abs(g(c + side * d / 4))
        except (ZeroDivisionError, ValueError, OverflowError):
            return None
        if not (mp.isfinite(y1) and mp.isfinite(y2)) or y1 == 0 or y2 == 0:
            return None
        P.append(mp.log(y2 / y1) / mp.log(4))
    return P[-1] if abs(P[-1] - P[-2]) < .05 else None


def soften(g, lo, hi, strong):
    """Change variable so that an integrable singularity at an end point disappears."""
    if (lo, 1) in strong:
        c, s, p = lo, 1, strong[lo, 1]
    elif (hi, -1) in strong:
        c, s, p = hi, -1, strong[hi, -1]
    else:
        return g, lo, hi
    k = int(mp.ceil(1 / (1 - p)))

    def h(u):
        t = c + s * u**k
        return g(t) * k * u**(k - 1) if t != c else mp.mpf(0)      # closer than the working precision can tell
    return h, mp.mpf(0), (hi - lo)**(mp.mpf(1) / k)


def finite(g0, pts, tol, strong=None):
    """Tanh-sinh over consecutive points; returns value and error."""
    total, err, size = mp.mpf(0), mp.mpf(0), mp.mpf(0)
    if strong:                                           # one singular end per piece
        pts = sorted(set(pts) | {(p + q) / 2 for p, q in zip(pts, pts[1:]) if (p, 1) in strong and (q, -1) in strong})
    for lo, hi in zip(pts, pts[1:]):
        g, lo, hi = soften(g0, lo, hi, strong or {})
        for deg in (6, 8):
            try:
                r, e = mp.quad(g, [lo, hi], error=True, maxdegree=deg)
            except (ZeroDivisionError, ValueError, OverflowError, TypeError, NoConvergence):
                raise Unsure('the integrand could not be evaluated')
            if not mp.isfinite(r):
                raise Unsure('no finite value')
            if e <= tol * max(abs(r), abs(total), mp.mpf(10)**-12):
                break
        else:
            m = (lo + hi) / 2                          # peaked integrand: halve once more
            (r1, e1), (r2, e2) = (mp.quad(g, s, error=True, maxdegree=8) for s in ([lo, m], [m, hi]))
            if abs(r1 + r2 - r) > 100 * tol * max(abs(r), 1) and e1 + e2 > tol * max(abs(r), 1):
                raise Unsure('the numerical rule did not settle')
            r, e = r1 + r2, e1 + e2
        if hi != mp.inf:                                  # rounding errors can explode next to an end point
            try:
                w = hi - lo
                top = max(abs(g(t)) for j in range(1, 24) for t in (lo + w * j / 24, lo + w * mp.mpf(2)**-j, hi - w * mp.mpf(2)**-j))
            except (ZeroDivisionError, ValueError, OverflowError, TypeError, NoConvergence):
                top = abs(r)
            if abs(r) > mp.mpf(10)**6 * (hi - lo) * top + tol * (abs(total) + 1):      # a rounding-sized remainder, as past a jump to 0, is harmless
                raise Unsure('not accurate enough near an end point')
        total, err, size = total + r, err + e, size + abs(r)
    return total, err, size


GL = {}


def gauss(n=16):
    if (n, mp.mp.prec) not in GL:
        X = []
        for k in range(1, n + 1):
            z = mp.cos(mp.pi * (k - mp.mpf(1) / 4) / (n + mp.mpf(1) / 2))
            for _ in range(8):
                p0, p1 = mp.mpf(1), z
                for j in range(2, n + 1):
                    p0, p1 = p1, ((2 * j - 1) * z * p1 - (j - 1) * p0) / j
                d = n * (z * p1 - p0) / (z * z - 1)
                z -= p1 / d
            X.append((z, 2 / ((1 - z * z) * d * d)))
        GL[n, mp.mp.prec] = X
    return GL[n, mp.mp.prec]


def panels(g, a, b, wave, fine=1, centre=0):
    """Gauss rule on panels no longer than a wave, and short compared with the distance from `centre`."""
    edges, t = [a], a
    while t < b:
        h = min(wave, max((t - centre) * mp.mpf('.6'), wave / 400)) / fine
        t = b if t + mp.mpf('1.25') * h >= b else t + h
        edges.append(t)
        if len(edges) > 4000:
            raise Unsure('too many oscillations')
    s = mp.mpf(0)
    for lo, hi in zip(edges, edges[1:]):
        m, h = (lo + hi) / 2, (hi - lo) / 2
        s += h * mp.fsum(w * g(m + z * h) for z, w in gauss())
    return s


def careful(g, a, b, wave):
    """Like panels, but splits any panel whose two halves disagree with it. Returns value and error."""
    rule = lambda lo, hi: (hi - lo) / 2 * mp.fsum(w * g((lo + hi) / 2 + z * (hi - lo) / 2) for z, w in gauss())
    edges, t = [a], a
    while t < b:
        h = min(wave, t * mp.mpf('.6'))
        t = b if t + mp.mpf('1.25') * h >= b else t + h
        edges.append(t)
    todo = [(lo, hi, rule(lo, hi), 0) for lo, hi in zip(edges, edges[1:])]
    size = sum(abs(q[2]) for q in todo)
    total = err = mp.mpf(0)
    n = 0
    while todo:
        lo, hi, r, k = todo.pop()
        m = (lo + hi) / 2
        r1, r2 = rule(lo, m), rule(m, hi)
        n += 1
        d = abs(r1 + r2 - r)
        if d < mp.mpf(10)**-15 * max(size, abs(r)) or k > 25 or n > 1500:
            total, err = total + r1 + r2, err + d
        else:
            todo += [(lo, m, r1, k + 1), (m, hi, r2, k + 1)]
    return total, err


def _window(t):
    """1 at t<=0, 0 at t>=1, infinitely smooth between."""
    if t <= 0:
        return mp.mpf(1)
    if t >= 1:
        return mp.mpf(0)
    p, q = mp.exp(-1 / (1 - t)), mp.exp(-1 / t)
    return p / (p + q)


def wynn(S):
    """Limit of a sequence by the epsilon rule; returns value and disagreement between the last two estimates."""
    old, cur, est = [mp.mpf(0)] * (len(S) + 1), list(S), [S[-1]]
    k = 1
    while len(cur) > 1:
        new = []
        for i in range(len(cur) - 1):
            d = cur[i + 1] - cur[i]
            if abs(d) < mp.mpf(10)**(-mp.mp.dps + 3) * max(1, abs(cur[i])):
                return (cur[i + 1], abs(d)) if k % 2 else (est[-1], abs(est[-1] - est[-2]) if len(est) > 1 else abs(d))
            new.append(old[i + 1] + 1 / d)
        old, cur = cur, new
        k += 1
        if k % 2:
            est.append(cur[-1])
    return est[-1], abs(est[-1] - est[-2]) if len(est) > 1 else mp.inf


def waves(f, x, v):
    """Growing arguments of oscillating functions: list of (function, exponent, frequency)."""
    out = []
    for n in sp.preorder_traversal(f):
        if (n.is_Function and type(n).__name__ in WAVES) or (n.is_Pow and n.base == sp.E and n.has(sp.I)):
            h = n.exp if n.is_Pow else n.args[-1]
            if not h.has(x):
                continue
            try:
                H = fn(h, x, v)
                X = mp.mpf(10)**6
                y1, y2 = H(X), H(2 * X)
                if n.is_Pow or type(n).__name__ in ('Hyp11', 'lowergamma', 'uppergamma', 'expint', 'ParD', 'Ei'):
                    y1, y2 = mp.im(y1), mp.im(y2)
                if not mp.isfinite(y1) or y1 == 0 or y2 == 0 or abs(y1) < 50:
                    continue
                d = mp.log(abs(y2 / y1)) / mp.log(2)
                if d > .05:
                    out.append((n, d, abs(y1) / X**d))
            except (CannotEvaluate, ValueError, ZeroDivisionError, OverflowError, TypeError):
                raise Unsure('the integrand could not be evaluated far out')
    return out


def by_logs(g, depth=0):
    """How g decays next to 1/x, told by x = e^u, where g becomes g(e^u) e^u ~ u^(-q): 'diverges', 'logs' for a finite integral with q up to 3,
    'power' for a faster decay, None when it cannot be told. 1/(x ln x) needs the step twice: 1/u, and then 1."""
    def steep(dps):
        with mp.workdps(dps):
            y = []
            for t in (40, 80, 160):
                w, s = mp.mpf(t), mp.mpf(1)
                for _ in range(depth + 1):
                    s *= mp.exp(w)
                    w = mp.exp(w)
                z = abs(g(w) * s)
                if not mp.isfinite(z) or not z:
                    return None
                y.append(mp.log(z))
            return (y[0] - y[1]) / mp.log(2), (y[1] - y[2]) / mp.log(2)
    try:
        p, q = steep(250), steep(400)                    # digits lost far out would differ between the two
    except (ZeroDivisionError, ValueError, OverflowError, TypeError, NoConvergence, MemoryError):
        return None
    if p is None or q is None or max(abs(a - b) for a, b in zip(p, q)) > 1e-9:
        return None
    if min(q) > mp.mpf('3.01'):
        return 'power'
    if max(q) < mp.mpf('.9'):
        return 'diverges' if min(q) > -1 or abs(q[0] - q[1]) < 1 else None
    # 1/(u ln u) has the power 1 + 1/ln u here, about 1.2 and falling: only a steady power, or one well above 1, tells
    if min(q) > mp.mpf('1.1') and abs(q[0] - q[1]) < mp.mpf('.015') or min(q) > mp.mpf('1.7'):
        return 'logs'
    if depth == 0:
        return {'power': 'logs'}.get(by_logs(g, 1), by_logs(g, 1))
    return None


def rotated(f, x, v, g, c, tol):
    """The tail of R(x) cos(w x + b) and the like, R a rational function that falls to 0: each wave e^(i w x) is followed up
    or down the complex plane from a point c' right of every pole of R, where it falls off like e^(-|w| t) instead of
    oscillating (Jordan's lemma). (value, error, size), or None when the integrand is not of this kind."""
    try:
        with mp.workdps(mp.mp.dps + 10):
            num = {k: sp.Float(mp.nstr(z, mp.mp.dps), mp.mp.dps) for k, z in v.items()}
        F = f.xreplace(num)
        if F.free_symbols != {x} or F.has(sp.Integral, sp.Sum, sp.Piecewise):
            return None
        top_, bottom = sp.fraction(sp.together(F))
        if not bottom.is_polynomial(x):
            return None
        group = {}
        for t in sp.Add.make_args(sp.expand(top_.rewrite(sp.exp))):
            ex = [q for q in sp.Mul.make_args(t) if isinstance(q, sp.exp) or q.is_Pow and q.base == sp.E]
            e = sp.Add(*[q.exp if q.is_Pow else q.args[0] for q in ex])
            R = sp.Mul(*[q for q in sp.Mul.make_args(t) if q not in ex]) / bottom
            if not R.is_rational_function(x) or R.has(sp.exp):
                return None
            P = sp.Poly(sp.expand(e), x)
            if P.degree() > 1:
                return None
            al, be = (P.all_coeffs() if P.degree() == 1 else [sp.Integer(0), P.as_expr()])
            al = sp.N(al, mp.mp.dps + 10)
            w = mp.mpf(str(sp.im(al)))
            if abs(sp.re(al)) > 1e-25 or abs(w) < 1e-12:
                return None                                   # a part that does not oscillate: the usual way
            key = round(float(w), 12)
            group[key] = (w, group.get(key, (0, 0))[1] + R * sp.exp(be))
        if not group:
            return None
        parts, top = [], mp.mpf(c)
        for w, R in group.values():
            n, d = sp.fraction(sp.cancel(sp.together(R)))
            Pn, Pd = sp.Poly(n, x), sp.Poly(d, x)
            if Pn.degree() >= Pd.degree():
                return None
            if Pd.degree() > 0:
                top = max(top, max(mp.re(mp.mpmathify(complex(z))) for z in Pd.nroots(n=mp.mp.dps)) + 1)
            parts.append((w, sp.lambdify(x, n / d, 'mpmath')))
        if (top - c) * max(abs(w) for w, _ in parts) > 400 * mp.pi:
            return None
        r, e, size = mp.mpf(0), mp.mpf(0), mp.mpf(0)
        if top > c:
            r, e, size = finite(g, [mp.mpf(c), top], tol)
        for w, h in parts:
            s = 1 if w > 0 else -1
            k = lambda t: h(top + 1j * s * t) * mp.exp(1j * w * (top + 1j * s * t)) * 1j * s
            end = (mp.mp.dps * mp.log(10) * 2 + 20) / abs(w)       # e^(-|w| t) is far below the working precision beyond
            y, err = mp.quad(k, [0, mp.mpf(1) / 4 / abs(w)] + [mp.mpf(2)**j / abs(w) for j in range(int(mp.log(end * abs(w), 2)) + 1)] + [end], error=True)
            r, e, size = r + y, e + err, size + abs(y)
        if abs(mp.im(r)) > mp.mpf(10)**-10 * max(abs(r), size, mp.mpf(10)**-20):
            return None                                       # the integrand was real: its integral must be
        e += abs(mp.im(r))
        r = mp.re(r)
        if not mp.isfinite(r) or e > mp.mpf(10)**-12 * max(abs(r), size):
            return None
        return r, e, size
    except Exception:
        return None


def tail(f, x, v, g, c, tol):
    """Integral from c to infinity, c beyond all singular points."""
    W = waves(f, x, v)
    if W and all(abs(q[1] - 1) <= .01 for q in W):
        got = rotated(f, x, v, g, c, tol)
        if got is not None:
            return got

    def size_at(t):
        try:
            return max(abs(g(t * s)) for s in (mp.mpf(1), mp.mpf('1.013'), mp.mpf('1.0371'), mp.mpf('1.171')))
        except (OverflowError, ValueError, ZeroDivisionError, NoConvergence):
            raise Unsure('the integrand could not be evaluated far out')
    far = max(c, mp.mpf(1))
    top = size_at(far) or mp.mpf(1)
    fast = size_at(far * 64) < top * mp.mpf(10)**-18
    if not W:
        if not fast:
            y1, y2 = size_at(far * mp.mpf(10)**5), size_at(far * mp.mpf(10)**7)
            if y1 and y2:
                p = mp.log(y1 / y2) / mp.log(100)
                if mp.mpf('.9') < p < mp.mpf('1.6'):
                    how = by_logs(g)
                    if how == 'diverges':
                        raise Diverges('the integrand decays too slowly, like 1/x up to logarithms')
                    if how == 'logs':
                        m = max(c + far, mp.mpf(3))
                        G = lambda u: g(mp.exp(u)) * mp.exp(u)
                        h = lambda w: G(1 / w) / w**2
                        q = slope(h, mp.mpf(0), 1)
                        if q is not None and q > mp.mpf('.97'):
                            raise Unsure('the integrand decays too slowly')
                        r1, e1, s1 = finite(g, [c, m], tol)
                        r2, e2, s2 = finite(h, [mp.mpf(0), 1 / mp.log(m)], tol, {(mp.mpf(0), 1): q} if q is not None and mp.mpf('.3') < q < mp.mpf('.97') else None)
                        return r1 + r2, e1 + e2, s1 + s2
                if p < mp.mpf('1.0005'):
                    if p > mp.mpf('.9'):                  # may still converge through logarithms: do not decide
                        raise Unsure('the integrand decays too slowly')
                    raise Diverges('the integrand does not decay fast enough')
        if fast:
            return finite(g, [c, c + far, c + 8 * far, mp.inf], tol)
        # algebraic decay: x = 1/u brings infinity to 0, where the remaining singularity is removed
        h, m = (lambda u: g(1 / u) / u**2), c + far
        q = slope(h, mp.mpf(0), 1)
        if q is not None and q > mp.mpf('.97'):
            raise Unsure('the integrand decays too slowly')
        r1, e1, s1 = finite(g, [c, m], tol)
        r2, e2, s2 = finite(h, [mp.mpf(0), 1 / m], tol, {(mp.mpf(0), 1): q} if q is not None and q > mp.mpf('.3') else None)
        return r1 + r2, e1 + e2, s1 + s2
    d = max(w[1] for w in W)
    if abs(d - 1) > .01:                                  # make the fastest phase linear
        d = mp.nint(d * 12) / 12
        G = lambda t: g(t**(1 / d)) * t**(1 / d - 1) / d
        c, far = c**d, far**d
    else:
        G = g
    omega = sum(w[2] for w in W if abs(w[1] - d) < .06 or abs(d - 1) <= .01 and abs(w[1] - 1) <= .01)
    if omega > 400:
        raise Unsure('the integrand oscillates too fast')
    P = 2 * mp.pi / omega
    wave = P * mp.mpf('.75')
    if fast:
        T = far
        while size_at(T if G is g else T**(1 / d)) > top * mp.mpf(10)**-20:
            T *= 1.5
        if (T - c) / P > 1500:
            raise Unsure('too many oscillations')
        r, e = careful(G, c, T, wave)
        return r, e, abs(r)
    y = [max(abs(G(max(far, P) * mp.mpf(4)**k * (1 + mp.mpf(j) * P / (far * mp.mpf(4)**k) / 7.3))) for j in range(16))
         for k in (6, 9)]                                 # envelope of the waves at two distances
    if y[1] >= y[0] * mp.mpf('.8'):
        raise (Diverges if y[1] > y[0] * mp.mpf('.98') else Unsure)('the integrand does not decay')
    step = max(4 * P, far * 2, mp.mpf(1))
    S, base, at, rough = [], mp.mpf(0), c, mp.mpf(0)
    for k in range(9):
        lo, hi = c + step * mp.mpf(2)**k / 2, c + step * mp.mpf(2)**k
        if (hi - at) / P > 1100:
            break
        if k < 2:                                         # resolution is tested where the integrand varies most
            r2, e = careful(G, at, lo, wave)
            rough += e
        else:
            r2 = panels(G, at, lo, wave)
        base += r2
        at = lo
        S.append(base + panels(lambda t: G(t) * _window((t - lo) / (hi - lo)), lo, hi, min(wave, (hi - lo) / 8)))
        if len(S) > 4:
            r, e = wynn(S)
            r2, _ = wynn(S[:-1])
            e = max(e, abs(r - r2)) + rough
            if e < mp.mpf(10)**-11 * max(abs(r), mp.mpf(10)**-3):
                return r, e, abs(r)
    if len(S) < 4:
        raise Unsure('too many oscillations')
    r, _ = wynn(S)
    r2, _ = wynn(S[:-1])
    e = abs(r - r2) + rough
    if not mp.isfinite(r) or e > mp.mpf(10)**-7 * max(abs(r), abs(S[0]), mp.mpf(10)**-3):
        raise Unsure('the oscillating tail did not settle')
    return r, e, abs(r)


def stable(f, x):
    """1 - cos u and exp(u) - 1 lose all digits near u = 0; write them as products."""
    def rule(s):
        if len(s.args) != 2:
            return s
        (c1, r1), (c2, r2) = (t.as_coeff_Mul() for t in s.args)
        if c1 != -c2:
            return s
        if 1 in (r1, r2):
            k, r = (c2, r2) if r1 == 1 else (c1, r1)
            if isinstance(r, sp.cos):
                return -2 * k * sp.sin(r.args[0] / 2)**2
            if isinstance(r, sp.cosh):
                return 2 * k * sp.sinh(r.args[0] / 2)**2
            if isinstance(r, sp.exp):
                return 2 * k * sp.exp(r.exp / 2) * sp.sinh(r.exp / 2)
        elif isinstance(r1, sp.exp) and isinstance(r2, sp.exp):
            u, w = r1.exp, r2.exp
            return 2 * c1 * sp.exp((u + w) / 2) * sp.sinh((u - w) / 2)
        return s
    return f.replace(lambda t: t.is_Add and t.has(x), rule)


def by_waves(f, x, a, b, v, tol):
    """A product of waves, such as sin 2x cos kx / x, as a sum of single waves, each integrated alone: the slow beat of the
    product (here with frequency |2 - k|) keeps its tail from settling. None when f is no such product or a part fails."""
    from sympy.simplify.fu import TR8
    g = f.subs({k: sp.Rational(z) if not isinstance(z, sp.Basic) else z for k, z in v.items()}) if v else f
    trig = (sp.sin, sp.cos)
    if g.free_symbols - {x} or not any(sum(1 for u in sp.Mul.make_args(t) for _ in [0] if isinstance(u, trig) or u.is_Pow and isinstance(u.base, trig)) >= 2
                                       or any(u.is_Pow and isinstance(u.base, trig) and u.exp.is_Integer and u.exp > 1 for u in sp.Mul.make_args(t))
                                       for t in sp.Add.make_args(sp.expand(g))):
        return None
    if a == -sp.oo and b == sp.oo:                           # over the whole line: fold, so that an odd part is exactly 0
        g = sp.expand(TR8(g) + TR8(g.subs(x, -x)))
        if g == 0:
            return mp.mpf(0), mp.mpf(10)**-15
        a = sp.Integer(0)
    terms = sp.Add.make_args(sp.expand(TR8(g)))
    if len(terms) < 2 or any(sum(1 for u in sp.Mul.make_args(t) if isinstance(u, trig) and u.has(x)) > 1 for t in terms):
        return None
    out, err = mp.mpf(0), mp.mpf(0)
    try:
        for t in terms:
            y, e = integrate(t, x, a, b, None, tol)
            out, err = out + y, err + abs(y) * e
    except (Diverges, Unsure):
        return None
    return out, max(err, mp.mpf(10)**-15 * abs(out)) / max(abs(out), mp.mpf(10)**-30)


def integrate(f, x, a, b, v=None, tol=None):
    """Value and relative error of the integral of f. Raises Diverges, Unsure or CannotEvaluate.

    Values in v may be exact SymPy numbers; they are converted at the working precision.
    A complex integrand is split into its real and imaginary parts, so that waves such as exp(i k x) are seen as waves.
    """
    a, b = sp.sympify(a), sp.sympify(b)
    if f.has(sp.I) and x.is_real:
        g = f.subs({k: sp.Rational(z) if not isinstance(z, sp.Basic) else z for k, z in (v or {}).items()}) if v else f
        if not any(not s.is_real for s in g.free_symbols - {x}):
            re, im = (sp.expand_complex(g).as_real_imag())
            out, err = mp.mpf(0), mp.mpf(0)
            for part, unit in ((re, 1), (im, mp.mpc(0, 1))):
                if part != 0:
                    y, e = integrate(part, x, a, b, None, tol)
                    out, err = out + unit * y, err + abs(y) * e
            return out, err / max(abs(out), mp.mpf(10)**-30)
    if b == sp.oo or a == -sp.oo:
        r = by_waves(f, x, a, b, v, tol)
        if r is not None:
            return r
    f = stable(f, x)
    try:
        return _integrate(f, x, a, b, v, tol, DPS)
    except Unsure as e:
        if not any(w in str(e) for w in ('settle', 'evaluated', 'finite', 'accurate')):
            raise
        return _integrate(f, x, a, b, v, tol, 2 * DPS + 5)        # often only digits were lost


def _integrate(f, x, a, b, v, tol, dps):
    given = v or {}
    with mp.workdps(dps + 170):                              # extra digits are used close to 0, see g below
        v = {k: value(z) if isinstance(z, sp.Basic) else mp.mpmathify(z) for k, z in given.items()}
    with mp.workdps(dps):
        tol = tol or mp.mpf(10)**-12
        A, B = mp.mpmathify(build(a)(v)), mp.mpmathify(build(b)(v))
        if mp.im(A) or mp.im(B):
            raise Unsure('complex limits')
        A, B = mp.re(A), mp.re(B)
        if A == B:
            return mp.mpf(0), mp.mpf(0)
        if A > B:
            r, e = _integrate(f, x, b, a, given, tol, dps)
            return -r, e
        if A == -mp.inf and B == mp.inf:
            r1, e1 = _integrate(f, x, sp.Integer(0), b, given, tol, dps)
            r2, e2 = _integrate(f.subs(x, -x), x, sp.Integer(0), b, given, tol, dps)
            return r1 + r2, e1 + e2
        if A == -mp.inf:
            return _integrate(f.subs(x, -x), x, -b, sp.oo, given, tol, dps)
        g0 = fn(f, x, v)

        def g(t):
            if 0 < t < 1e-3:                                  # terms may cancel: add digits in proportion
                with mp.workdps(dps + min(170, int(-4 * mp.mag(t) * .302))):
                    y = g0(t)
                y = +y
            else:
                y = g0(t)
            if isinstance(y, mp.mpc) and y.imag == 0:
                return y.real
            return y
        inf = B == mp.inf
        end = A + 30 if inf else B
        pts = breaks(f, x, v, A, end)
        strong = {}
        if len(pts) > 12:
            if inf:
                return many(f, x, v, g, A, tol)
            raise Unsure('too many singular points')
        for c, sides in [(A, (1,))] + [(p, (-1, 1)) for p in pts] + ([] if inf else [(B, (-1,))]):
            for s in sides:
                p = slope(g, c, s)
                if p is not None and p > mp.mpf('.97'):
                    if p > mp.mpf('1.03') or c in pts or _pure(g, c, s):
                        raise Diverges('a singular point at %s' % mp.nstr(c, 6))
                    raise Unsure('a strong singular point at %s' % mp.nstr(c, 6))
                if p is not None and p > mp.mpf('.3'):
                    strong[c, s] = p
        if dps == DPS and strong:
            k = max([int(mp.ceil(1 / (1 - p))) for (c, _), p in strong.items() if c != 0] or [0])
            if k > 8:
                raise Unsure('a strong singular point')
            if k or max(strong.values()) > mp.mpf('.6'):
                return _integrate(f, x, a, b, given, tol, max(2 * DPS if k > 2 else 30, 14 * k))
        if inf:
            c = max(A + 1, (pts[-1] if pts else A) + 1)
            mids = _cuts(f, x, v, [A] + pts + [c])
            r1, e1, s1 = finite(g, mids, tol, strong)
            r2, e2, s2 = tail(f, x, v, g, c, tol)
            r, e, s = r1 + r2, e1 + e2, s1 + s2
        else:
            r, e, s = finite(g, _cuts(f, x, v, [A] + pts + [B]), tol, strong)
        zero = False                                          # does it cancel to 0, as sin 3x sin x over (0, pi) does?
        if not inf and abs(r) < mp.mpf(10)**-16 and e < mp.mpf(10)**-14:
            top = max(abs(g(A + (B - A) * mp.mpf(j) / 24)) for j in range(1, 24)) * (B - A)
            zero = max(abs(r), e) < mp.mpf(10)**-15 * top
        if not zero and e > mp.mpf(10)**-7 * max(abs(r), s * mp.mpf(10)**-3):
            raise Unsure('not accurate enough')
        if isinstance(r, mp.mpc) and abs(r.imag) < 1e-14 * max(abs(r), s):
            r = r.real
        return r, max(e, mp.mpf(10)**-15 * max(abs(r), s)) / max(abs(r), mp.mpf(10)**-30)      # relative to the value: near 0 that is large


def many(f, x, v, g, A, tol):
    """To infinity past many jumps or corners (a sawtooth times e^(-sx)): only when the integrand has fallen far below its size
    near A by some end point; then the pieces between the jumps up to there are added and the rest is left out, its size
    counted in the error."""
    near = max([abs(g(A + mp.mpf(j) / 8)) for j in range(1, 9)] + [mp.mpf(10)**-30])
    for L in (30, 60, 120, 240):
        end = A + L
        far = max(abs(g(end - L * mp.mpf(j) / 194)) for j in range(0, 97))      # half the stretch: a wave may be 0 for a while
        if far < near * mp.mpf(10)**-17:
            break
    else:
        raise Unsure('too many singular points')
    pts = breaks(f, x, v, A, end, n=max(240, 32 * L))
    if len(pts) > 2000:
        raise Unsure('too many singular points')
    r, e, s = finite(g, _cuts(f, x, v, [A] + pts + [end]), tol)
    e += far * 4
    if e > mp.mpf(10)**-7 * max(abs(r), s * mp.mpf(10)**-3):
        raise Unsure('not accurate enough')
    if isinstance(r, mp.mpc) and abs(r.imag) < 1e-14 * max(abs(r), s):
        r = r.real
    return r, max(e, mp.mpf(10)**-15 * max(abs(r), s)) / max(abs(r), mp.mpf(10)**-30)      # relative to the value: near 0 that is large


def _pure(g, c, s):
    """True when f*distance tends to a non-zero constant: a genuine 1/distance singularity."""
    d = [mp.mpf(10)**-k for k in (8, 11)]
    y = [abs(g(c + s * h)) * h for h in d]
    return y[0] > 0 and abs(y[1] / y[0] - 1) < .01


def _cuts(f, x, v, pts):
    """Split long oscillating stretches so that each piece holds only a few waves."""
    W = [n for n in sp.preorder_traversal(f) if n.is_Function and type(n).__name__ in WAVES and n.args[-1].has(x)]
    out = [pts[0]]
    for lo, hi in zip(pts, pts[1:]):
        k = 1
        for n in W:
            try:
                H = fn(n.args[-1], x, v)
                Y = [H(lo + (hi - lo) * mp.mpf(j) / 16) for j in range(1, 16)]
                k = max(k, int(sum(abs(p - q) for p, q in zip(Y, Y[1:])) / 12) + 1)
            except Exception:
                pass
        k = min(k, 40)
        out += [lo + (hi - lo) * mp.mpf(j) / k for j in range(1, k + 1)]
    return out
