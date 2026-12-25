"""Fourier series of f on (a, b), repeated with the period T = b - a:   mean + sum over n of a_n cos(n w x) + b_n sin(n w x),  w = 2 pi/T.

f may hold powers of x, exponentials, sines and cosines, and |u|, sign u, max, min, where the interval is split. Each piece is written as
c x^m e^(s x), whose integral against e^(-i n w x) is elementary; where s = i n w for one n, that coefficient is worked out by itself."""
import random

import mpmath as mp
import sympy as sp

from .clock import TimeUp, limit
from .closed import FOLDS
from .sample import values
from .worked import L, node


class NotThisKind(Exception):
    pass


def index(letters):
    return next(sp.Symbol(c, integer=True, positive=True) for c in 'nkmj' if c not in {s.name for s in letters})


def settings(p):
    """Values for the letters, to tell which of two ends is the larger one."""
    if not p.letters:
        return {}
    v = values(p.letters, p.conditions + p.assumed, random.Random(3), whole={s for s in p.letters if s.is_integer})
    if v is None:
        raise NotThisKind
    return v


def pieces(f, x, a, b, env):
    """[(formula, from, to)] with |u|, sign u, max and min gone."""
    F = [t for t in f.atoms(*FOLDS) if t.has(x)]           # also nested, sign(|x| - c): cut where each argument is 0
    if any(u.args[0].has(*FOLDS) and any(q.args[0].has(*FOLDS) for q in u.args[0].atoms(*FOLDS)) for u in F):
        raise NotThisKind                                   # three deep
    n = lambda e, z=None: float(sp.N(sp.sympify(e).subs({**env, **({x: z} if z is not None else {})}), 30))
    H = [h for t in F for h in ([t.args[0] - q for q in t.args[1:]] if isinstance(t, (sp.Max, sp.Min)) else [t.args[0]])]
    A, B, cuts = n(a), n(b), []
    for h in H:
        z = sp.solveset(h, x, sp.Interval.open(a, b)) if not env else sp.FiniteSet(*sp.solve(h, x))
        if not isinstance(z, sp.FiniteSet) and z != sp.S.EmptySet:
            raise NotThisKind
        for c in map(sp.simplify, z):
            if sp.im(sp.N(c.subs(env))) == 0 and A + 1e-9 < n(c) < B - 1e-9 and all(abs(n(c) - n(q)) > 1e-9 for q in cuts):
                cuts.append(c)
    E, out = [a, *sorted(cuts, key=n), b], []
    if len(E) > 12:
        raise NotThisKind
    for u, v in zip(E, E[1:]):
        m = sp.Float((n(u) + n(v)) / 2, 30)
        at = lambda e: n(e, m)
        g = f.replace(sp.Abs, lambda q: q if at(q) > 0 else -q).replace(sp.sign, lambda q: sp.Integer(1 if at(q) > 0 else -1))
        g = g.replace(lambda t: isinstance(t, sp.Max), lambda t: max(t.args, key=at)).replace(lambda t: isinstance(t, sp.Min), lambda t: min(t.args, key=at))
        out.append((sp.expand(g), u, v))
    return out


def terms(g, x):
    """g as [(c, m, s, d)]: the sum of c x^m e^(s x) e^(i d x), with s and d real."""
    g = sp.expand(g.replace(lambda q: isinstance(q, (sp.sinh, sp.cosh)), lambda q: q.rewrite(sp.exp)))
    out = []
    for t in sp.Add.make_args(g):
        row = [(sp.Integer(1), 0, sp.Integer(0), sp.Integer(0))]
        for q in sp.Mul.make_args(t):
            b, e = q.as_base_exp()
            if not q.has(x):
                new = [(q, 0, 0, 0)]
            elif b == x and e.is_Integer and e > 0:
                new = [(1, int(e), 0, 0)]
            elif not b.has(x) and e.is_polynomial(x) and sp.degree(e, x) == 1:
                s, c = sp.Poly(e * sp.log(b), x).all_coeffs()
                new = [(sp.exp(c), 0, s, 0)]
            elif isinstance(b, (sp.sin, sp.cos)) and e.is_Integer and 0 < e <= 8 and b.args[0].is_polynomial(x) and sp.degree(b.args[0], x) == 1:
                w, c = sp.Poly(b.args[0], x).all_coeffs()
                one = [(unit(c) / 2, 0, 0, w), (unit(-c) / 2, 0, 0, -w)] if isinstance(b, sp.cos) else \
                    [(unit(c) / (2 * sp.I), 0, 0, w), (-unit(-c) / (2 * sp.I), 0, 0, -w)]
                new = [(sp.Integer(1), 0, 0, 0)]
                for _ in range(int(e)):
                    new = [(c1 * c2, 0, 0, d1 + d2) for c1, _, _, d1 in new for c2, _, _, d2 in one]
            else:
                raise NotThisKind
            row = [(c1 * c2, m1 + m2, s1 + s2, d1 + d2) for c1, m1, s1, d1 in row for c2, m2, s2, d2 in new]
        out += row
    same = {}
    for c, m, s, d in out:
        key = (m, sp.simplify(s), sp.simplify(d))
        same[key] = sp.expand(same.get(key, 0) + c)
    return [(c, m, s, d) for (m, s, d), c in same.items() if c != 0]


def unit(z):
    """e^(i z)"""
    z = sp.expand(sp.simplify(z))
    for t in sp.Add.make_args(z):                            # e^(4 pi i n/3) = e^(-2 pi i n/3) for a whole number n
        r = t / sp.pi
        c, q = r.as_coeff_Mul()
        if q.is_Symbol and q.is_integer and c.is_Rational and abs(c) > 1:
            z += (c - 2 * sp.floor(c / 2) - c - (2 if c - 2 * sp.floor(c / 2) > 1 else 0)) * sp.pi * q
    return sp.cos(z) + sp.I * sp.sin(z)


def transform(P, x, n, w):
    """The integral of f e^(-i n w x) over the pieces, n a letter or a number."""
    total = sp.Integer(0)
    for T, u, v in P:
        for c, m, s, d in T:
            beta = sp.simplify(s + sp.I * (d - n * w))
            for z, sign in ((v, 1), (u, -1)):
                if beta == 0:
                    total += sign * c * sp.sympify(z)**(m + 1) / (m + 1)
                    continue
                q = d - n * w                                  # 1/beta = (s - i q)/(s^2 + q^2), so that i stays above
                Q = sum((-1)**j * sp.ff(m, j) * sp.sympify(z)**(m - j) * (-sp.I / q if s == 0 else (s - sp.I * q) / (s**2 + q**2))**(j + 1) for j in range(m + 1))
                total += sign * c * sp.exp(s * z) * unit(d * z) * unit(-n * w * z) * Q
    return total


def neat(e, n):
    e = short(e, n)
    if e.is_Mul and (-1)**n - 1 in e.args:                  # -2 ((-1)^n - 1)/n is 2 (1 - (-1)^n)/n
        if e.could_extract_minus_sign():
            return sp.Mul(-e / ((-1)**n - 1), 1 - (-1)**n)
    if e.is_Mul and (-1)**n in e.args and e.could_extract_minus_sign():        # -2 (-1)^n/n is 2 (-1)^(n + 1)/n
        return sp.Mul(-e / (-1)**n, (-1)**(n + 1))
    return e


def short(e, n):
    """With (-1)^n collected."""
    s = sp.Dummy('s')
    e = sp.expand(sp.expand(e, complex=False))
    q = sp.expand(sp.powsimp(e).subs((-1)**n, s))
    if q.has(s) and q.is_polynomial(s):
        c = [0, 0]
        for (j,), v in sp.Poly(q, s).terms():
            c[j % 2] += v
        one, two = (sp.factor(sp.simplify(v)) for v in c)
        if one == 0 or two == 0:
            return one + two * (-1)**n
        both = [sp.factor(one + two * s).subs(s, (-1)**n), one + two * (-1)**n]
        return min(both, key=sp.count_ops)
    A = sp.simplify(e)
    return min((A, sp.factor(A)), key=sp.count_ops)


def real_parts(Q, x, j, w, T, n):
    """a_j and b_j from the integral of f e^(-i j w x), one kind of term of f at a time."""
    kinds = {}
    for E, u, v in Q:
        for c, m, s, d in E:
            key = next((q for q in ((s, d), (s, -d)) if q in kinds), (s, d))
            kinds.setdefault(key, []).append(([(c, m, s, d)], u, v))
    out = []
    J = [sp.expand(transform(R, x, j, w)) for R in kinds.values()]
    for e in (1, -1):                                        # f is real: 2/T times the real part, and minus the imaginary part
        parts = []
        for q in J:
            real, imag = q.coeff(sp.I, 0), q.coeff(sp.I, 1)
            if real.has(sp.I) or imag.has(sp.I):
                raise NotThisKind
            parts.append(neat(sp.simplify(2 * (real if e == 1 else -imag) / T), n))
        total = sp.Add(*parts)
        if len(parts) > 1:
            try:
                with limit(3):
                    total = min((total, neat(total, n)), key=sp.count_ops)
            except TimeUp:
                pass
        out.append(total)
    return out


def coefficients(p):
    """dict(mean, an, bn, single: [(n, a, b)], n, w, pieces)"""
    d = p.data
    from .fns import to_sympy
    f, x, a, b, n = to_sympy(d['f']), d['x'], d['a'], d['b'], d['n']
    T = sp.simplify(b - a)
    w = sp.simplify(2 * sp.pi / T)
    P = pieces(f, x, a, b, settings(p))
    Q = [(terms(g, x), u, v) for g, u, v in P]
    mean = sp.simplify(sp.expand(transform(Q, x, sp.Integer(0), w)).coeff(sp.I, 0) / T)
    mean = min((mean, sp.simplify(sp.expand(mean.rewrite(sp.cos)))), key=sp.count_ops)
    an, bn = real_parts(Q, x, n, w, T, n)
    alone = sorted({abs(int(r)) for E, _, _ in Q for _, _, s, d in E for r in [sp.simplify(d / w)] if s == 0 and r.is_Integer and r != 0})
    if len(alone) > 12:
        raise NotThisKind
    single = []
    for j in alone:
        A, B = real_parts(Q, x, sp.Integer(j), w, T, n)
        if not (fits(an, n, j, A) and fits(bn, n, j, B)):                  # the general formula has no value there, or another one
            single.append((j, A, B))
    bad = (sp.I, sp.nan, sp.zoo, sp.oo)
    if any(v.has(*bad) for v in (mean, an, bn, *[q for s in single for q in s[1:]])):
        raise NotThisKind
    return dict(mean=mean, an=an, bn=bn, single=single, n=n, w=w, T=T, pieces=P, free=[sp.simplify(d / w) for E, _, _ in Q for _, _, s, d in E if s == 0 and (d / w).free_symbols])


def fits(e, n, j, v):
    num, den = sp.fraction(sp.together(e))
    return den.subs(n, j) != 0 and sp.simplify(e.subs(n, j) - v) == 0


def packed(c):
    return sp.Tuple(c['mean'], c['an'], c['bn'], *[sp.Tuple(*map(sp.sympify, s)) for s in c['single']])


def coefficient(v, n, j):
    """(a_j, b_j) from the packed answer."""
    for s in v[3:]:
        if s[0] == j:
            return s[1], s[2]
    return v[1].subs(n, j), v[2].subs(n, j)


def partial(v, n, w, x, N):
    out = v[0]
    for j in range(1, N + 1):
        A, B = coefficient(v, n, j)
        out += A * sp.cos(j * w * x) + B * sp.sin(j * w * x)
    return out


def written(v, n, w, x):
    """The series in LaTeX."""
    arg = L(sp.simplify(n * w * x))
    J = [int(s[0]) for s in v[3:]]
    out = [] if v[0] == 0 else [L(v[0])]
    for s in v[3:]:
        for c, t in ((s[1], sp.cos), (s[2], sp.sin)):
            if c != 0:
                out.append(L(c * t(sp.simplify(s[0] * w * x))))
    first = next(j for j in range(1, 99) if j not in J)
    skip = [j for j in J if j > first]
    low = '%s=%d' % (L(n), first) if not skip else '\\substack{%s=%d \\\\ %s}' % (L(n), first, ' \\\\ '.join('%s \\ne %d' % (L(n), j) for j in skip))
    waves = [(c, t) for c, t in ((v[1], '\\cos'), (v[2], '\\sin')) if c != 0]
    if waves:
        less = all(c.could_extract_minus_sign() for c, _ in waves)        # the minus before the sum
        waves = [(-c, t) for c, t in waves] if less else waves
        part = lambda c, t: '%s %s\\left(%s\\right)' % ('\\left(%s\\right)' % L(c) if c.is_Add else L(c), t, arg)
        one = part(*waves[0]) if len(waves) == 1 else '\\left(%s\\right)' % ' + '.join(part(*q) for q in waves).replace('+ -', '- ')
        out.append(('- ' if less else '') + '\\sum_{%s}^{\\infty} %s' % (low, one))
    return ' + '.join(out).replace('+ -', '- ') or '0'


def parity(f, x, a, b, env):
    """'even', 'odd' or '' for f repeated with its period."""
    from .numeric import build
    F = build(f)
    e = {k: mp.mpf(int(z.p)) / int(z.q) for k, z in env.items()}
    A, B = (mp.re(build(sp.sympify(q))(e)) for q in (a, b))
    T = B - A
    if sp.simplify(a + b) != 0 and sp.simplify(a) != 0:
        return ''
    at = lambda t: mp.re(F({**e, x: A + (t - A) % T}))
    S = [(at(q * T), at(-q * T)) for q in map(mp.mpf, ('.0371', '.1137', '.2519', '.3313', '.4447'))]
    big = max(abs(q) for s in S for q in s) + mp.mpf('1e-30')
    return 'even' if all(abs(u - v) < 1e-12 * big for u, v in S) else 'odd' if all(abs(u + v) < 1e-12 * big for u, v in S) else ''


def steps(p, a):
    d, v = p.data, a.value
    c = coefficients(p)
    if packed(c) != v and not same(packed(c), v):          # the same coefficients, perhaps simplified another way
        return []
    x, n, T, w = d['x'], d['n'], c['T'], c['w']
    f, lo, hi = d['f'], d['a'], d['b']
    N, arg = L(n), L(sp.simplify(n * w * x))
    env = settings(p)
    kind = parity(f, x, lo, hi, env)
    out = [node('The period is $T = %s$, so $\\omega = \\frac{2\\pi}{T} = %s$. The coefficients are $a_%s = \\frac{2}{T} \\int f \\cos(%s)\\,d%s$ and $b_%s = \\frac{2}{T} \\int f \\sin(%s)\\,d%s$ over one period' % (L(T), L(w), N, arg, L(x), N, arg, L(x)))]
    if kind:
        out.append(node('The function is %s: $f(-%s) = %sf(%s)$. So %s' % (kind, L(x), '-' if kind == 'odd' else '', L(x), 'every $b_%s$ is 0' % N if kind == 'even' else 'the mean and every $a_%s$ are 0' % N)))
    P = c['pieces']
    if len(P) > 1:
        out.append(node('Split the interval: ' + ', '.join('$f = %s$ on $(%s, %s)$' % (L(sp.factor_terms(g)), L(u), L(q)) for g, u, q in P)))
    ig = lambda g, u, q: '\\int_{%s}^{%s} %s\\,d%s' % (L(u), L(q), g, L(x))
    br = lambda g: '\\left(%s\\right)' % L(g) if g.is_Add else '' if g == 1 else '-' if g == -1 else L(g)
    live = [q for q in P if q[0] != 0]
    if kind != 'odd':
        out.append(node('The mean: $\\frac{1}{T} \\int f\\,d%s = %s %s = %s$' % (L(x), '' if T == 1 else L(1 / T), '%s' if len(live) == 1 else '\\left(%s\\right)', '%s') % ( ' + '.join(ig(br(sp.factor_terms(g)) or '1', u, q) for g, u, q in live), L(v[0]))))
    for name, fn, val in (('a', sp.cos, v[1]), ('b', sp.sin, v[2])):
        if kind == ('odd' if name == 'a' else 'even'):
            continue
        sub = []
        for g, u, q in live:
            F = by_parts(terms(g, x), x, n, w, fn)
            if F is not None:
                sub.append(node('%s: $\\int %s %s\\,d%s = %s$' % ('By parts' if any(t[1] for t in terms(g, x)) else 'An antiderivative', br(sp.factor_terms(g)), '\\%s(%s)' % ('cos' if fn == sp.cos else 'sin', arg), L(x), L(F))))
        E = [t for g, _, _ in live for t in terms(g, x)]
        if any(t[3] for t in E):
            sub.append(node('Turn products of waves into sums, as $\\sin A \\cos B = \\frac{1}{2}\\left(\\sin(A + B) + \\sin(A - B)\\right)$, $\\cos A \\cos B = \\frac{1}{2}\\left(\\cos(A - B) + \\cos(A + B)\\right)$ and $\\sin A \\sin B = \\frac{1}{2}\\left(\\cos(A - B) - \\cos(A + B)\\right)$, and integrate each'))
        if any(t[2] for t in E):
            sub.append(node('By parts twice, the integral comes back: ' + ('$\\int e^{s x} \\cos(k x)\\,dx = \\frac{e^{s x} \\left(s \\cos(k x) + k \\sin(k x)\\right)}{s^2 + k^2}$' if fn == sp.cos else
                                                                        '$\\int e^{s x} \\sin(k x)\\,dx = \\frac{e^{s x} \\left(s \\sin(k x) - k \\cos(k x)\\right)}{s^2 + k^2}$')))
        ends = [z for _, u, q in live for z in (u, q)]
        facts = []
        for z in dict.fromkeys(ends):
            t = sp.simplify(n * w * z)
            if t != 0 and not t.could_extract_minus_sign() and sp.cos(t) != sp.cos(t, evaluate=False):
                facts.append('$\\cos(%s) = %s$ and $\\sin(%s) = %s$' % (L(t), L(sp.cos(t)), L(t), L(sp.sin(t))))
        if facts:
            sub.append(node('At the ends use ' + ', '.join(facts)))
        out.append(node('$%s_%s = %s %s = %s$' % (name, N, '' if T == 2 else L(2 / T), '%s' if len(live) == 1 else '\\left(%s\\right)', '%s') % ( ' + '.join(ig('%s \\%s(%s)' % (br(sp.factor_terms(g)), 'cos' if fn == sp.cos else 'sin', arg), u, q) for g, u, q in live), L(val)) +
                        (' for $%s \\ne %s$' % (N, ', '.join(str(s[0]) for s in v[3:])) if len(v) > 3 else ''), sub))
    for s in v[3:]:
        out.append(node('For $%s = %s$ the formula does not hold, because the function holds a wave of that frequency itself. Worked out directly: $a_{%s} = %s$, $b_{%s} = %s$' % (N, s[0], s[0], L(s[1]), s[0], L(s[2]))))
    out.append(node('So $f(%s) \\sim %s$' % (L(x), written(v, n, w, x))))
    return out


def same(u, v):
    if len(u) != len(v):
        return False
    try:
        return all(sp.simplify(sp.sympify(p) - sp.sympify(q)) == 0 if not isinstance(p, sp.Tuple) else same(p, q) for p, q in zip(u, v))
    except (TypeError, ValueError):
        return False


def by_parts(E, x, n, w, fn):
    """An antiderivative of the sum of c x^m e^(s x) e^(i d x) times cos or sin(n w x), as a real formula, for s = d = 0 only."""
    if any(s != 0 or d != 0 for _, _, s, d in E):
        return None
    F, k = sp.Integer(0), n * w
    for c, m, _, _ in E:
        for j in range(m + 1):
            F += c * sp.ff(m, j) * x**(m - j) * sp.Integer(1) / k**(j + 1) * (sp.sin(k * x + j * sp.pi / 2) if fn == sp.cos else sp.sin(k * x + (j - 1) * sp.pi / 2))
    return sp.expand(sp.simplify(F))
