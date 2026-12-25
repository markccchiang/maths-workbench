"""Last changes to the form of a checked answer, so that it reads as in a textbook.

Each step proposes a form that is better by construction, not merely shorter: ln|x - 1| for ln(x - 1), no floor or
atan2 where a plain formula will do, real functions for complex exponentials, one root for a product of roots. A form
is only ever a proposal: present.tidy() puts it through the same numerical check and drops it when that fails.
"""
import random

import mpmath as mp
import sympy as sp

from .numeric import CannotEvaluate, cond, value
from .sample import spread_values

FAIL = (CannotEvaluate, ValueError, TypeError, ZeroDivisionError, OverflowError, AttributeError, KeyError)


def variable(p):
    d = p.data
    return d.get('t') if p.type == 'ilaplace' else d['x'] if p.type in ('indefinite', 'ode', 'derivative') else None


def points(p, conds=(), many=40):
    """Values of the letters and the variable at which the problem makes sense, x of both signs included."""
    x = variable(p)
    syms = list(p.letters) + ([x] if x is not None and x not in p.letters else [])
    cs = list(p.conditions) + list(p.assumed) + list(conds)
    known = [c for c in cs if c.free_symbols <= set(syms)]
    rng, out = random.Random(3), []
    try:
        tests = [cond(c) for c in known]
    except CannotEvaluate:
        return []
    for i in range(many):
        v = spread_values(syms, known, rng, {s for s in p.letters if s.is_integer}, i) if syms else {}
        if v is None:
            return out
        if x is not None and not x.is_positive and i % 2:
            w = {**v, x: -v[x]}
            if all(t({k: mp.mpf(int(z.p)) / int(z.q) for k, z in w.items()}) for t in tests):
                v = w
        if p.type in ('indefinite', 'derivative'):
            try:
                y = mp.mpmathify(value(p.data['f'], v))
                if not mp.isfinite(y) or abs(mp.im(y)) > 1e-12 * (1 + abs(y)):
                    continue
            except FAIL:
                continue
        out.append(v)
    return out


def signs(u, pts):
    """The signs u takes at the points: a subset of {-1, 1}, or None where it is complex or cannot be worked out."""
    got = set()
    for v in pts:
        try:
            y = mp.mpmathify(value(u, v))
        except FAIL:
            return None
        if not mp.isfinite(y) or y == 0:
            continue
        if abs(mp.im(y)) > 1e-12 * abs(y):
            return None
        got.add(1 if mp.re(y) > 0 else -1)
    return got


def real_logs(e, p, pts):
    """ln u with u < 0 everywhere -> ln(-u); with both signs -> ln|u|. Either changes an antiderivative by constants only."""
    if p.type != 'indefinite' and not (p.type == 'ode' and not p.data['ics']):
        return e
    if p.type == 'ode' and p.data['eq'].has(sp.log) or p.type == 'ode' and any(q.exp.q == 2 for q in p.data['eq'].atoms(sp.Pow) if q.exp.is_Rational):
        return e
    x = p.data['x']

    def one(t):
        u = t.args[0]
        if not u.has(x) or isinstance(u, sp.Abs) or not u.free_symbols <= set(p.letters) | {x}:
            return t
        if (-u).is_Pow and (-u).exp.is_Integer:
            u = -u
        if u.is_Pow and u.exp.is_Integer and u.exp % 2 == 0:
            return u.exp * sp.log(sp.Abs(u.base))
        s = signs(u, pts)
        return sp.log(sp.expand(-u)) if s == {-1} else sp.log(sp.Abs(u)) if s == {-1, 1} else t
    return e.replace(lambda t: isinstance(t, sp.log), one)


def no_floor(e, p, pts):
    """A floor term that only joins the pieces of an arctangent: the joined form without it, where there is one."""
    if p.type != 'indefinite' or not e.has(sp.floor):
        return e
    from .repair import atan_straight
    bare = sp.expand(e).replace(lambda t: isinstance(t, sp.floor), lambda t: sp.Integer(0))
    return next((r for r in atan_straight(bare, p.data['x']) if not r.has(sp.floor)), e)


def circle(e, p, pts):
    """K/(a + b sin u + c cos u) with a > sqrt(b^2 + c^2): with r = sqrt(a^2 - b^2 - c^2), an antiderivative without
    jumps is K/r (u + 2 arctan((b cos u - c sin u)/(a + r + b sin u + c cos u))). sin^2 and cos^2 are written with 2x."""
    if p.type != 'indefinite' or not e.has(sp.atan):
        return e
    from .present import weight
    x = p.data['x']
    K, den = sp.fraction(sp.together(p.data['f']))
    den = sp.expand(den)
    if K.has(x) or not den.has(sp.sin, sp.cos):
        return e
    if any(q.exp == 2 and isinstance(q.base, (sp.sin, sp.cos)) for q in den.atoms(sp.Pow)) or any(len(q.atoms(sp.sin, sp.cos)) == 2 for q in sp.Add.make_args(den)):
        den = sp.expand(den.replace(lambda t: t.is_Pow and t.exp == 2 and isinstance(t.base, sp.sin), lambda t: (1 - sp.cos(2 * t.base.args[0])) / 2)
                        .replace(lambda t: t.is_Pow and t.exp == 2 and isinstance(t.base, sp.cos), lambda t: (1 + sp.cos(2 * t.base.args[0])) / 2)
                        .replace(lambda t: t.is_Mul and len([q for q in t.args if isinstance(q, (sp.sin, sp.cos))]) == 2, sp.trigsimp))
        n = sp.ilcm(*[t.as_coeff_Mul()[0].q for t in sp.Add.make_args(den)])
        K, den = K * n, sp.expand(den * n)
    us = {t.args[0] for t in den.atoms(sp.sin, sp.cos)}
    if len(us) != 1 or not (m := sp.diff(u := us.pop(), x)).is_number or not m.is_nonzero:
        return e
    b, c = den.coeff(sp.sin(u)), den.coeff(sp.cos(u))
    a = sp.expand(den - b * sp.sin(u) - c * sp.cos(u))
    if any(z.has(x) for z in (a, b, c)) or signs(a, pts) != {1} or signs(r2 := sp.factor(a**2 - b**2 - c**2), pts) != {1}:
        return e
    r = sp.sqrt(sp.expand(r2))
    k = sp.gcd_list([b, c, a + r]) if all(z.is_Integer for z in (b, c, a + r)) else 1
    b, c, s = b / k, c / k, (a + r) / k
    G = sp.simplify(K / (r * m)) * (u + 2 * sp.atan((b * sp.cos(u) - c * sp.sin(u)) / (s + b * sp.sin(u) + c * sp.cos(u))))
    g = sp.gcd_terms(G)
    return min(G, g, key=weight) if weight(min(G, g, key=weight)) < weight(e) or e.has(sp.floor) else e


def plain_polynomial(e, p, pts):
    """atan2, floor and arg in one letter, where the value is really a polynomial with coefficients a + b pi."""
    syms = list(e.free_symbols)
    if not e.has(sp.atan2, sp.floor, sp.arg) or len(syms) != 1 or len(pts) < 8:
        return e
    s = syms[0]
    with mp.workdps(40):
        rows = {v[s]: mp.re(mp.mpmathify(value(e, v))) for v in pts}
        xs = list(rows)[:8]
        for deg in (1, 2, 3):
            A = mp.matrix([[mp.mpf(int(q.p)) / int(q.q)**1 if j == 1 else (mp.mpf(int(q.p)) / int(q.q))**j for j in range(deg + 1)] for q in xs[:deg + 1]])
            try:
                c = mp.lu_solve(A, mp.matrix([rows[q] for q in xs[:deg + 1]]))
            except ZeroDivisionError:
                return e
            if all(abs(sum(c[j] * (mp.mpf(int(q.p)) / int(q.q))**j for j in range(deg + 1)) - rows[q]) < mp.mpf(10)**-12 for q in xs):
                out = 0
                for j in range(deg + 1):
                    with mp.workdps(20):
                        rel = [0, 0, 0, 0] if abs(c[j]) < 1e-12 else mp.pslq([c[j], mp.mpf(1), mp.pi, mp.pi**2], tol=mp.mpf(10)**-13, maxcoeff=500, maxsteps=5000)
                    if rel is None or rel[0] == 0 and any(rel) or max(map(abs, rel)) > 500:
                        return e
                    if rel[0]:
                        out += -(rel[1] + rel[2] * sp.pi + rel[3] * sp.pi**2) / sp.Integer(rel[0]) * s**j
                return sp.factor(out)
    return e


def one_root(e, p, pts):
    """(a^2 - b^2)^2 sqrt(a^2 - b^2) / (a^8 - ...) -> (a^2 - b^2)^(-3/2): gather whole powers of what is under a root."""
    if e.is_Mul:                                        # (a - b)^(3/2) (a + b)^(3/2) -> (a^2 - b^2)^(3/2)
        half = [q for q in e.args if q.is_Pow and q.exp.is_Rational and q.exp.q == 2 and q.base.is_Add]
        if len(half) == 2 and half[0].exp == half[1].exp and len(sp.Add.make_args(sp.expand(half[0].base * half[1].base))) == 2:
            e = e / half[0] / half[1] * sp.expand(half[0].base * half[1].base)**half[0].exp
    for r in sorted({q.base for q in e.atoms(sp.Pow) if q.exp.is_Rational and q.exp.q == 2 and q.base.is_Add}, key=str):
        if not e.is_Mul:
            return e
        u = sp.Dummy('u', positive=True)
        half = [q for q in e.args if q.is_Pow and q.base == r and q.exp.is_Rational and q.exp.q == 2]
        if len(half) != 1 or not r.is_polynomial(*r.free_symbols):
            return e
        rest = e / half[0]
        if not rest.is_rational_function(*r.free_symbols):
            return e
        best = min(((sp.factor(sp.cancel(rest * r**k)), k) for k in range(-4, 5)), key=lambda z: (z[0].count_ops(), abs(z[1])))
        e = best[0] * r**(half[0].exp - best[1])
    return e


def turned(e, p=None, pts=()):
    """sqrt(1/E) -> 1/sqrt(E), ln(-1/E) -> -ln(-E)."""
    e = e.replace(lambda t: t.is_Pow and t.exp == sp.S.Half and t.base.is_Pow and t.base.exp == -1, lambda t: t.base.base**sp.Rational(-1, 2))

    def log(t):
        num, den = sp.fraction(sp.together(t.args[0]))
        return -sp.log(sp.expand(den / num)) if num.is_Number and den.is_Add else t
    return e.replace(lambda t: isinstance(t, sp.log), log)


def squares(e, p=None, pts=()):
    """c - c cos^2 u -> c sin^2 u, and the like."""
    def one(t):
        if len(t.args) == 2:
            for q, r in (t.args, t.args[::-1]):
                for f, g in ((sp.cos, sp.sin), (sp.sin, sp.cos)):
                    k = sp.cancel(r / q)
                    if not q.has(f, g) and k.is_Mul and len(k.args) == 2 and k.args[0] == -1 and k.args[1].is_Pow and k.args[1].exp == 2 and isinstance(k.args[1].base, f):
                        return q * g(k.args[1].base.args[0])**2
        return t
    return e.replace(lambda t: t.is_Add, one)


def merge_roots(e, p=None, pts=()):
    """sqrt(2) sqrt(x + 1/2) -> sqrt(2x + 1), 2 sqrt(x + 1/4) -> sqrt(4x + 1)."""
    def one(t):
        c, rest = t.as_coeff_Mul()
        num = [q for q in t.args if q.is_Pow and q.base.is_Integer and q.exp == sp.S.Half]
        for q in t.args:
            if q.is_Pow and q.exp == sp.S.Half and q.base.is_Add:
                den = sp.ilcm(1, *[z.as_coeff_Mul()[0].q for z in q.base.args])
                if den == 1 and not (num and len(num) + 1 + (c != 1) == len(t.args) and abs(c) == 1):
                    continue
                k = sp.prod([z.base for z in num]) * (abs(c)**2 if c.is_Rational else 1)
                m = sp.expand(k * q.base)
                if all(z.as_coeff_Mul()[0].q == 1 for z in sp.Add.make_args(m)):
                    others = [z for z in t.args if z is not q and z not in num and not z.is_Rational]
                    return sp.sign(c) * sp.Mul(*others) * sp.sqrt(m)
        return t
    return e.replace(lambda t: t.is_Mul, one)


def hyperbolic(e, p=None, pts=()):
    """(e^k - 1) e^(-k^2/4 - k/2) -> 2 sinh(k/2) e^(-k^2/4)."""
    def one(t):
        ex = [q for q in t.args if isinstance(q, sp.exp)]
        for q in t.args:
            if q.is_Add and len(q.args) == 2 and len(ex) == 1:
                z = [w for w in q.args if isinstance(w, sp.exp)]
                r = [w for w in q.args if w in (1, -1)]
                if len(z) == len(r) == 1:
                    k = z[0].args[0]
                    f = sp.cosh(k / 2) if r[0] == 1 else sp.sinh(k / 2)
                    g = sp.expand(ex[0].args[0] + k / 2)
                    if len(sp.Add.make_args(g)) < len(sp.Add.make_args(sp.expand(ex[0].args[0]))):
                        return sp.Mul(*[w for w in t.args if w is not q and w is not ex[0]]) * 2 * f * sp.exp(g)
        return t
    return e.replace(lambda t: t.is_Mul, one)


def half_bessel(e, p=None, pts=()):
    """Bessel functions of order 1/2, 3/2, ... are elementary."""
    kinds = (sp.besselj, sp.bessely, sp.besseli, sp.besselk)
    half = lambda t: isinstance(t, kinds) and t.args[0].is_Rational and t.args[0].q == 2 and abs(t.args[0]) < 4
    return sp.simplify(e.replace(half, sp.expand_func)) if any(map(half, e.atoms(*kinds))) else e


def split_logs(e, p=None, pts=()):
    """ln((2a/(a + b))^(2a) ...) -> 2a ln(2a/(a + b)) + ..., and the logarithm of a long fraction by its prime factors."""
    def one(t):
        u = t.args[0]
        if any(q.exp.free_symbols for q in u.atoms(sp.Pow)) and not u.is_Add:
            r = sp.Add(*[(lambda b, n: n * sp.log(b))(*q.as_base_exp()) for q in sp.Mul.make_args(u)])
            return r
        c, rest = u.as_coeff_Mul()
        if c.is_Rational and c > 0 and max(c.p, c.q) > 10**9 and rest.is_positive:
            return sum(n * sp.log(b) for b, n in sp.factorrat(c).items()) + sum(q.as_base_exp()[1] * sp.log(q.as_base_exp()[0]) for q in sp.Mul.make_args(rest) if q != 1)
        return t
    r = e.replace(lambda t: isinstance(t, sp.log), one)
    return sp.expand(r) if r != e and not r.free_symbols else r


def harmonics(e, p, pts):
    """psi(n + 1) + gamma -> H_n for a whole number n."""
    if p.type != 'sum' or not e.has(sp.polygamma) or not e.has(sp.EulerGamma):
        return e
    r = sp.expand(e.replace(lambda t: isinstance(t, sp.polygamma) and t.args[0] == 0 and (t.args[1] - 1).free_symbols and (t.args[1] - 1).is_integer,
                            lambda t: sp.harmonic(t.args[1] - 1) - sp.EulerGamma))
    return e if r.has(sp.EulerGamma) else r


def known_hyper(e, p=None, pts=()):
    """0F2(1/3, 2/3; x^3/27) = sum x^(3k)/(3k)!, by the cube roots of 1."""
    third, two = sp.Rational(1, 3), sp.Rational(2, 3)

    def one(t):
        if tuple(t.args[0]) == () and set(t.args[1]) == {third, two}:
            x = sp.powdenest(sp.root(27 * t.args[2], 3), force=True)
            return (sp.exp(x) + 2 * sp.exp(-x / 2) * sp.cos(sp.sqrt(3) * x / 2)) / 3
        return t
    return e.replace(lambda t: isinstance(t, sp.hyper), one)


def oscillation(e, p, pts):
    """C1 e^(r x) + C2 e^(s x) with complex r, s under the problem's conditions: e^(mx) (C1 cos qx + C2 sin qx)."""
    if p.type != 'ode' or p.data['ics'] or not e.is_Add or len(e.args) != 2:
        return e
    x, C = p.data['x'], sorted((s for s in e.free_symbols if s.name in ('C1', 'C2')), key=str)
    ex = [[q for q in t.args if isinstance(q, sp.exp)] for t in e.args if t.is_Mul]
    if len(C) != 2 or len(ex) != 2 or any(len(q) != 1 for q in ex) or any(not (t / q[0]) in C for t, q in zip(e.args, ex)):
        return e
    A, B = (sp.expand(q[0].args[0] / x) for q in ex)
    m, h2 = sp.simplify((A + B) / 2), sp.simplify(((A - B) / 2)**2)
    if m.has(x) or h2.has(x) or signs(h2, pts) != {-1}:
        return e
    q = sp.sqrt(sp.expand(-h2))
    return sp.exp(m * x) * (C[0] * sp.cos(q * x) + C[1] * sp.sin(q * x))


def positive_parts(e, p, pts):
    """A factor that is negative everywhere is written the other way round: -1/(sin x - 1) -> 1/(1 - sin x)."""
    if not pts:
        return e

    def one(t):
        s, out, flat = 1, [], []
        for q in t.args:
            b, n = q.as_base_exp()
            if b.is_Add and n.is_Integer and b.free_symbols <= set(pts[0]) and signs(b, pts) == {-1}:
                out.append(sp.Pow(sp.expand(-b) if not any(z.is_Pow and z.base.is_Add for z in b.args) else -b, n))
                s *= -1 if n % 2 else 1
            else:
                out.append(q)
        c = t.as_coeff_Mul()[0]
        if c.is_negative and s == 1:                     # -(x - pi)/2 -> (pi - x)/2
            i = next((i for i, q in enumerate(out) if q.is_Add and 2 * sum(z.could_extract_minus_sign() for z in q.args) >= len(q.args)), None)
            if i is not None:
                out[i] = sp.Add(*[-z for z in out[i].args])
                return sp.Mul(-c, *[q for q in out if q != c])
        if s == 1 and all(a == b for a, b in zip(out, t.args)):
            return t
        if s == -1:
            for i, q in enumerate(out):                  # a minus left over goes into a sum with mostly minuses
                if q.is_Add and 2 * sum(z.could_extract_minus_sign() for z in q.args) >= len(q.args):
                    out[i], s = sp.Add(*[-z for z in q.args]), 1
                    break
        return s * sp.Mul(*out)
    return e.replace(lambda t: t.is_Mul, one)


def secants(e, p, pts):
    """For an integrand with sec or tan: c ln(1 + sin u) - c ln(1 - sin u) = 2c ln|sec u + tan u|, and sin u/cos^2 u = sec u tan u."""
    from .fns import to_sympy
    if p is None or p.type != 'indefinite' or not to_sympy(p.data['f']).has(sp.sec, sp.tan):
        return e
    terms, out = list(sp.Add.make_args(sp.expand(e))), []
    used = set()
    for i, t in enumerate(terms):
        c, g = t.as_independent(p.data['x'], as_Add=False)
        if i in used or not isinstance(g, sp.log):
            continue
        u = g.args[0]
        if isinstance(u, sp.Abs):
            u = u.args[0]
        for j, q in enumerate(terms):
            d, h = q.as_independent(p.data['x'], as_Add=False)
            if j != i and j not in used and isinstance(h, sp.log) and sp.simplify(c + d) == 0:
                v = h.args[0].args[0] if isinstance(h.args[0], sp.Abs) else h.args[0]
                w = sp.expand(u - 1)
                if isinstance(w, sp.sin) and sp.expand(v - 1 + w) == 0:
                    used |= {i, j}
                    out.append(2 * c * sp.log(sp.Abs(sp.sec(w.args[0]) + sp.tan(w.args[0]))))
                    break
    if not used:
        return e
    rest = sp.Add(*[t for i, t in enumerate(terms) if i not in used]).replace(
        lambda q: q.is_Mul and any(isinstance(z, sp.sin) for z in q.args) and any(z.is_Pow and isinstance(z.base, sp.cos) and z.exp == -2 for z in q.args),
        lambda q: q.replace(lambda z: z.is_Pow and isinstance(z.base, sp.cos) and z.exp == -2, lambda z: sp.sec(z.base.args[0]) / sp.cos(z.base.args[0])).replace(
            lambda z: isinstance(z, sp.sin), lambda z: sp.tan(z.args[0]) * sp.cos(z.args[0])))
    return sp.Add(*out) + rest


def expanded_exponentials(e, p, pts):
    """A solution with starting values as a sum of exponentials, e^x/2 - e^(2x) + e^(3x)/2, not (e^x - 1)^2 e^x/2."""
    if p is None or p.type != 'ode' or not p.data.get('ics') or e.is_Add or not e.has(sp.exp):
        return e
    r = sp.expand(e)
    if r.is_Add and all(q.as_independent(p.data['x'], as_Add=False)[1].is_Mul or isinstance(q.as_independent(p.data['x'], as_Add=False)[1], sp.exp) for q in r.args) and \
            sp.count_ops(r) <= 1.5 * sp.count_ops(e) + 4:
        return r
    return e


def digamma_imaginary(e, p=None, pts=()):
    """Im psi(1 + i c) = pi coth(pi c)/2 - 1/(2c) for real c, as in sum 1/(k^2 + a^2) = (pi a coth(pi a) - 1)/(2a^2)."""
    def one(t):
        g = t.args[0]
        if isinstance(g, sp.polygamma) and g.args[0] == 0:
            c = sp.expand((g.args[1] - 1) / sp.I)
            if c.is_real and c.free_symbols and not c.has(sp.I):
                return sp.pi * sp.coth(sp.pi * c) / 2 - 1 / (2 * c)
        return t
    r = e.replace(lambda t: isinstance(t, sp.im), one)
    return sp.factor(sp.together(r)) if r != e else e


STEPS = [half_bessel, harmonics, digamma_imaginary, split_logs, known_hyper, circle, no_floor, plain_polynomial, one_root, turned, merge_roots, hyperbolic, oscillation, squares, real_logs, positive_parts, secants, expanded_exponentials]          # secants after real_logs: it needs ln(1 - sin x)


def polish(e, p, conds=()):
    """The forms after each step that changed something, the last one first."""
    out, pts = [e], points(p, conds)
    for step in STEPS:
        try:
            r = step(out[-1], p, pts)
        except FAIL + (sp.PolynomialError, NotImplementedError, RecursionError):
            continue
        if r != out[-1] and not r.has(sp.nan, sp.zoo):
            out.append(r)
    return out[:0:-1]
