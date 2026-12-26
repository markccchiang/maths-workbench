"""Worked steps for Taylor series, sums and Laplace transforms.

As in gr/worked.py, each route works out its own result and is shown only when that result equals the checked answer.
"""
import sympy as sp

from .fns import to_sympy
from .worked import L, node, ptext, same

Z, K = sp.Symbol('z'), sp.Symbol('K', integer=True, nonnegative=True)


def close(u, v, p=None):
    """Equal: exactly, or at several values allowed by the problem's conditions (so that, say, artanh x and its
    logarithm form are compared where 0 < x < 1, not on another branch)."""
    try:
        if sp.simplify(sp.expand(u - v)) == 0:
            return True
    except Exception:
        pass
    if p is None or not (sp.sympify(u).free_symbols | sp.sympify(v).free_symbols):
        return same(u, v)
    import random
    from .sample import values
    syms = sorted(sp.sympify(u).free_symbols | sp.sympify(v).free_symbols, key=str)
    rng, good = random.Random(11), 0
    for _ in range(6):
        at = values(syms, p.conditions + p.assumed, rng, whole={z for z in syms if z.is_integer})
        if not at:
            continue
        k = p.data.get('s') if 'halves' in p.data else None        # a Fourier transform for every real k: k < 0 too
        for w in [at] + ([{**at, k: -abs(at[k])}] if k in at else []):
            try:
                x, y = complex(sp.N(sp.sympify(u).subs(w), 30)), complex(sp.N(sp.sympify(v).subs(w), 30))
            except (TypeError, ValueError, ZeroDivisionError):
                continue
            if abs(x - y) > 1e-9 * max(1, abs(x), abs(y)):
                return False
        good += 1
    return good >= 3


# --- Taylor series

KNOWN = {                                    # name, series of F(u) about 0, as a function of u and the order
    sp.exp: ('e^{u} = \\sum \\frac{u^k}{k!}', lambda u, n: sum(u**k / sp.factorial(k) for k in range(n + 1))),
    sp.sin: ('\\sin u = \\sum \\frac{(-1)^k u^{2k+1}}{(2k+1)!}', lambda u, n: sum((-1)**k * u**(2 * k + 1) / sp.factorial(2 * k + 1) for k in range(n // 2 + 1))),
    sp.cos: ('\\cos u = \\sum \\frac{(-1)^k u^{2k}}{(2k)!}', lambda u, n: sum((-1)**k * u**(2 * k) / sp.factorial(2 * k) for k in range(n // 2 + 1))),
    sp.sinh: ('\\sinh u = \\sum \\frac{u^{2k+1}}{(2k+1)!}', lambda u, n: sum(u**(2 * k + 1) / sp.factorial(2 * k + 1) for k in range(n // 2 + 1))),
    sp.cosh: ('\\cosh u = \\sum \\frac{u^{2k}}{(2k)!}', lambda u, n: sum(u**(2 * k) / sp.factorial(2 * k) for k in range(n // 2 + 1))),
    sp.atan: ('\\arctan u = \\sum \\frac{(-1)^k u^{2k+1}}{2k+1}', lambda u, n: sum((-1)**k * u**(2 * k + 1) / (2 * k + 1) for k in range(n // 2 + 1))),
}


def cut(e, x, n):
    """Terms up to x^n."""
    e = sp.expand(e)
    return sp.Add(*[t for t in sp.Add.make_args(e) if sp.degree(t, x) <= n]) if e.is_polynomial(x) else None


def monomial(g, x):
    """g = c x^m with m >= 1?"""
    c, r = g.as_independent(x, as_Add=False)
    return r == x or r.is_Pow and r.base == x and r.exp.is_Integer and r.exp > 0


def series0(f, x, n, depth=0):
    """(nodes, polynomial) for the series of f about x = 0 up to x^n, or None."""
    if depth > 4:
        return None
    if not f.has(x):
        return [], f
    if f.is_polynomial(x):
        return [], cut(f, x, n)
    if f.is_Add:
        parts = [series0(t, x, n, depth + 1) for t in f.args]
        if any(p is None for p in parts):
            return None
        P = cut(sum(p[1] for p in parts), x, n)
        return [node('Add the series of the terms: $%s$' % L(P), [m for p in parts for m in p[0]])], P
    if f.is_Mul:
        c, g = f.as_independent(x)
        if c != 1:
            r = series0(g, x, n, depth + 1)
            return (r[0], cut(c * r[1], x, n)) if r else None
        u, v = f.args[0], sp.Mul(*f.args[1:])
        A, B = series0(u, x, n, depth + 1), series0(v, x, n, depth + 1)
        if not A or not B:
            return None
        P = cut(A[1] * B[1], x, n)
        return A[0] + B[0] + [node('Multiply the two series and keep the terms up to $%s^{%d}$: $\\left(%s\\right)\\left(%s\\right) = %s + \\dots$' % (
            L(x), n, L(A[1]), L(B[1]), L(P)))], P
    if f.is_Pow and not f.exp.has(x):
        b, r = f.base, f.exp
        c0 = b.subs(x, 0)
        if c0 != 0 and (b - c0).is_polynomial(x):
            u = sp.expand(b / c0 - 1)
            P = cut(c0**r * sum(sp.binomial(r, k) * u**k for k in range(n + 1)), x, n)
            if P is None:
                return None
            return [node('Use the binomial series $(1 + u)^{r} = \\sum \\binom{r}{k} u^k$ with $%s = %s\\,(1 + u)$, $u = %s$, $r = %s$: $%s + \\dots$' % (
                L(f.base), L(c0), L(u), L(r), L(P)))], P
        return None
    if isinstance(f, sp.log):
        b = f.args[0]
        c0 = b.subs(x, 0)
        if c0 == 1:
            if b.is_polynomial(x):
                S, pre = ([], sp.expand(b - 1)), ''
            else:
                S = series0(b, x, n, depth + 1)
                if not S:
                    return None
                S, pre = (S[0], cut(S[1] - 1, x, n)), 'Write $%s = 1 + u$, so ' % L(b)
            P = cut(sum((-1)**(k + 1) * S[1]**k / k for k in range(1, n + 1)), x, n)
            return S[0] + [node(pre + ('use' if pre else 'Use') + ' $\\ln(1 + u) = u - \\frac{u^2}{2} + \\frac{u^3}{3} - \\dots$ with $u = %s$: $%s + \\dots$' % (L(S[1]), L(P)))], P
        return None
    if type(f) in KNOWN and len(f.args) == 1:
        g = f.args[0]
        name, S = KNOWN[type(f)]
        if g == x:
            P = cut(S(x, n), x, n)
            return [node('The known series $%s$: $%s + \\dots$' % (name, L(P)))], P
        if g.subs(x, 0) == 0:
            inner = ([], g) if g.is_polynomial(x) else series0(g, x, n, depth + 1)
            if not inner:
                return None
            P = cut(S(inner[1], n), x, n)
            return inner[0] + [node('Put $u = %s$ into the known series $%s$: $%s + \\dots$' % (L(inner[1]), name, L(P)))], P
    return None


def quotient0(f, x, n):
    """f = p/q with both series known: long division."""
    if isinstance(f, (sp.tan, sp.sec)):
        num, den = (sp.sin(f.args[0]), sp.cos(f.args[0])) if isinstance(f, sp.tan) else (sp.Integer(1), sp.cos(f.args[0]))
    else:
        num, den = sp.fraction(sp.together(f))
    if not den.has(x):
        return None
    A, B = series0(num, x, n), series0(den, x, n)
    if not A or not B or B[1].subs(x, 0) == 0:
        return None
    P = cut(sp.series(A[1] / B[1], x, 0, n + 1).removeO(), x, n)
    if P is None:
        return None
    return A[0] + B[0] + [node('Divide the series (long division), keeping the terms up to $%s^{%d}$: $\\frac{%s}{%s} = %s + \\dots$' % (
        L(x), n, L(A[1]), L(B[1]), L(P)))], P


def formula(f, x, a, n):
    """Taylor's formula: the coefficients are f^(k)(a)/k!."""
    if n > 8:
        return None
    rows, P, d, shown = [], 0, f, []
    t = x - a
    for k in range(n + 1):
        v = sp.simplify(d.subs(x, a))
        if v.has(sp.nan, sp.zoo, sp.oo):
            return None
        rows.append('f%s(%s) = %s' % ("'" * k if k < 4 else '^{(%d)}' % k, L(a), L(v)))
        P += v / sp.factorial(k) * t**k
        if v != 0:
            cf = v / sp.factorial(k)
            neg = cf.could_extract_minus_sign()
            body = sp.latex(-cf if neg else cf)
            if k:
                base = '\\left(%s\\right)' % L(t) if t.is_Add else L(t)
                body = ('' if (-cf if neg else cf) == 1 else body + '\\,') + base + ('^{%d}' % k if k > 1 else '')
            shown.append((' - ' if neg else ' + ') + body)
        d = sp.diff(d, x)
    return [node("Use Taylor's formula, $f(%s) = \\sum \\frac{f^{(k)}(%s)}{k!} (%s)^k$" % (L(x), L(a), L(t)),
                 [node('$%s$' % ',\\ '.join(rows[i:i + 3])) for i in range(0, len(rows), 3)]),
            node('So the series is $%s + \\dots$' % ('-' + ''.join(shown)[3:] if shown[0].startswith(' - ') else ''.join(shown)[3:]))], P


def taylor_steps(p, a):
    d = p.data
    f, x, x0, n = to_sympy(d['f']), d['x'], d['a'], d['n']
    r = None
    if x0 == 0:
        r = series0(f, x, n) or quotient0(f, x, n)
        if r and not r[0]:
            r = None                                   # a polynomial: nothing to explain
    r = r or formula(f, x, x0, n)
    if not r or not close(r[1], a.value, p):
        return None
    return r[0]


# --- sums

def zeta_even(p):
    return (-1)**(p // 2 + 1) * sp.bernoulli(p) * (2 * sp.pi)**p / (2 * sp.factorial(p))


TABLE = [                                    # term in K and z, first K, value, name
    (Z**K / sp.factorial(K), 0, sp.exp(Z), 'the series of $e^{z}$'),
    ((-1)**K * Z**(2 * K + 1) / sp.factorial(2 * K + 1), 0, sp.sin(Z), 'the series of $\\sin z$'),
    ((-1)**K * Z**(2 * K) / sp.factorial(2 * K), 0, sp.cos(Z), 'the series of $\\cos z$'),
    (Z**(2 * K + 1) / sp.factorial(2 * K + 1), 0, sp.sinh(Z), 'the series of $\\sinh z$'),
    (Z**(2 * K) / sp.factorial(2 * K), 0, sp.cosh(Z), 'the series of $\\cosh z$'),
    (Z**K / K, 1, -sp.log(1 - Z), 'the series $-\\ln(1 - z) = \\sum_{k \\ge 1} \\frac{z^k}{k}$'),
    ((-1)**(K + 1) * Z**K / K, 1, sp.log(1 + Z), 'the series $\\ln(1 + z) = \\sum_{k \\ge 1} \\frac{(-1)^{k+1} z^k}{k}$'),
    ((-1)**K * Z**(2 * K + 1) / (2 * K + 1), 0, sp.atan(Z), 'the series $\\arctan z = \\sum \\frac{(-1)^k z^{2k+1}}{2k+1}$'),
    (Z**(2 * K + 1) / (2 * K + 1), 0, sp.atanh(Z), 'the series $\\operatorname{artanh} z = \\sum \\frac{z^{2k+1}}{2k+1}$'),
    (Z**K, 0, 1 / (1 - Z), 'the geometric series $\\sum_{k \\ge 0} z^k = \\frac{1}{1 - z}$'),
]


def bases(f, k):
    """Candidates for z: the bases raised to powers that grow with k."""
    out = {sp.Integer(1), sp.Integer(-1)}
    for t in sp.preorder_traversal(f):
        if t.is_Pow and t.exp.has(k) and not t.base.has(k):
            c = sp.Poly(t.exp, k).all_coeffs()[0] if t.exp.is_polynomial(k) else None
            if c is not None and c != 0:
                out |= {t.base**sp.sign(c), t.base**c}
    return out


def known_sum(f, k, lo):
    for term, first, value, name in TABLE:
        if first != lo:
            continue
        for z in bases(f, k):
            T = term.subs(Z, z).subs(K, k)
            try:
                c = sp.simplify(sp.combsimp(f / T))
            except Exception:
                continue
            if c.has(k) or c == 0:
                continue
            v = sp.simplify(c * value.subs(Z, z))
            return [node('This is %s%s with $z = %s$: $%s$' % (name, '' if c == 1 else ', times $%s$' % L(c), L(z), L(v)),
                         cite=('sum(%s, %s, %s, oo)' % (ptext(T), k, first), value.subs(Z, z)))], v
    return None


def zeta_sum(f, k, lo):
    """1/k^p, its alternating form, and odd k only."""
    if lo != 1:
        return None
    for form, fac, what in ((1 / k**Z, sp.Integer(1), '\\zeta(%s) = \\sum_{k \\ge 1} \\frac{1}{k^{%s}}'),
                            ((-1)**(k + 1) / k**Z, 1 - 2**(1 - Z), '\\eta(%s) = \\left(1 - 2^{1-%s}\\right)\\zeta(%s)'),
                            (1 / (2 * k - 1)**Z, 1 - 2**(-Z), '\\sum \\frac{1}{(2k-1)^{%s}} = \\left(1 - 2^{-%s}\\right)\\zeta(%s)')):
        m = sp.Wild('m', exclude=[k])
        hit = f.match(form.subs(Z, m))
        if not hit or hit[m].has(k):
            continue
        s = hit[m]
        z = zeta_even(int(s)) if s.is_Integer and s > 0 and s % 2 == 0 else sp.zeta(s)
        v = sp.simplify(fac.subs(Z, s) * z)
        text = what % ((L(s),) * what.count('%s'))
        extra = ' and $\\zeta(%s) = %s$ (Euler)' % (L(s), L(z)) if z != sp.zeta(s) else ''
        return [node('Use $%s$%s: $%s$' % (text, extra, L(v)), cite=('sum(%s, %s, 1, oo)' % (ptext(form.subs(Z, s)), k), sp.simplify(fac.subs(Z, s) * z)))], v
    return None


def beta_sum(f, k, lo):
    """Dirichlet's beta: the alternating sum over odd numbers, (-1)^(k+1)/(2k - 1)^s from k = 1 or (-1)^k/(2k + 1)^s from 0."""
    if lo not in (0, 1):
        return None
    odd = 2 * k - 1 if lo == 1 else 2 * k + 1
    pw = [t for t in sp.preorder_traversal(f) if t.is_Pow and sp.expand(t.base - odd) == 0 and t.exp.is_Integer and t.exp < 0]
    if len(pw) != 1:
        return None
    m = int(-pw[0].exp)
    if m > 3:
        return None                                           # higher odd powers: by the secant series, with fuller steps (worked_sums)
    form = (-1)**(k + lo) / odd**m                             # (-1)^(k+1) from k = 1, (-1)^k from k = 0
    c = sp.simplify(f / form)
    if c.has(k) or c == 0:
        return None
    if m == 1:
        why = [node(r'Put $x = 1$ in $\arctan x = \sum_{k \ge 0} \frac{(-1)^k x^{2k+1}}{2k+1}$, which holds up to $x = 1$ (Leibniz): $1 - \frac{1}{3} + \frac{1}{5} - \dots = \arctan 1 = \frac{\pi}{4}$')]
        b = sp.pi / 4
    elif m == 2:
        why = [node(r"This is Catalan's constant: $G = 1 - \frac{1}{3^2} + \frac{1}{5^2} - \dots \approx 0.91597$, which has no simpler closed form known")]
        b = sp.Catalan
    elif m % 2:
        j = (m - 1) // 2
        b = (-1)**j * sp.euler(2 * j) * sp.pi**m / (4**(j + 1) * sp.factorial(2 * j))
        if m == 3:
            why = [node(r'On $(0, \pi)$, $x(\pi - x)$ has the Fourier sine series $\frac{8}{\pi} \sum_{k \ge 1} \frac{\sin (2k-1)x}{(2k-1)^3}$'),
                   node(r'Put $x = \frac{\pi}{2}$, where the sine of each odd multiple of $\frac{\pi}{2}$ is $1$ or $-1$ in turn: $\frac{\pi^2}{4} = \frac{8}{\pi} \sum_{k \ge 1} \frac{(-1)^{k+1}}{(2k-1)^3}$, so the sum is $\frac{\pi^3}{32}$')]
        else:
            why = [node(r'For odd $s = 2j + 1$, $\beta(s) = \frac{(-1)^j E_{2j}\,\pi^{s}}{4^{j+1} (2j)!}$ with the Euler numbers $E_{2j}$ (Euler): $\beta(%d) = %s$' % (m, L(b)))]
    else:
        return None
    v = sp.simplify(c * b)
    head = node(r"This is Dirichlet's beta function $\beta(%d) = \sum_{k \ge 0} \frac{(-1)^k}{(2k+1)^{%d}}$%s" % (m, m, '' if c == 1 else ', times $%s$' % L(c)))
    return [head] + why + ([node('So the sum is $%s$' % L(v))] if c != 1 else []), v


def derived_geometric(f, k, lo):
    """P(k) z^k: apply z d/dz to the geometric series once per power of k."""
    for z in bases(f, k) - {1, -1}:
        P = sp.simplify(f / z**k)
        if not P.is_polynomial(k) or P.has(z) and z.free_symbols & P.free_symbols:
            continue
        deg = sp.degree(P, k)
        if deg < 1 or deg > 3 or lo not in (0, 1):
            continue
        w = sp.Symbol('w')
        S, rows = 1 / (1 - w), []
        Ss = [S]
        for m in range(1, deg + 1):
            S = sp.factor(w * sp.diff(S, w))
            Ss.append(S)
            kk = lambda j: '' if j == 0 else 'k' if j == 1 else 'k^{%d}' % j
            rows.append(node('$\\sum %s w^k = w \\frac{d}{dw} \\sum %s w^k = %s$' % (kk(m), kk(m - 1), L(S))))
        coeffs = sp.Poly(P, k).all_coeffs()[::-1]
        total = sum(c * Ss[m] for m, c in enumerate(coeffs))
        if lo == 1 and coeffs[0] != 0:
            total -= coeffs[0]                      # the k = 0 term of the constant part
        v = sp.simplify(total.subs(w, z))
        return [node('Start from the geometric series $\\sum_{k \\ge 0} w^k = \\frac{1}{1 - w}$. Multiplying by $w \\frac{d}{dw}$ multiplies each term by $k$', rows),
                node('Here $%s = \\left(%s\\right) w^k$ with $w = %s$: $%s$' % (L(f), L(P), L(z), L(v)))], v
    return None


def exponential(f, k, lo):
    """P(k) z^k / k!: write P with falling factorials k(k-1)...(k-m+1); each gives z^m e^z."""
    if lo not in (0, 1):
        return None
    for z in bases(f, k) | {sp.Integer(1)}:
        P = sp.simplify(sp.combsimp(f * sp.factorial(k) / z**k))
        if P.has(z) and z != 1 or not P.is_polynomial(k) or sp.degree(P, k) < 1 or sp.degree(P, k) > 4:
            continue
        m = sp.degree(P, k)
        ff = [sp.ff(k, j) for j in range(m + 1)]
        c = sp.symbols('c0:%d' % (m + 1))
        sol = sp.solve(sp.Poly(sp.expand(sum(ci * fj for ci, fj in zip(c, ff)) - P), k).all_coeffs(), c, dict=True)
        if not sol:
            return None
        cs = [sol[0][ci] for ci in c]
        v = sp.simplify(sum(cj * z**j for j, cj in enumerate(cs)) * sp.exp(z) - (cs[0] if lo == 1 else 0))
        parts = ' + '.join('%s\\,%s' % (L(cj), L(ff[j])) if cj != 1 else L(ff[j]) for j, cj in enumerate(cs) if cj != 0)
        return [node('Write $%s = %s$ with falling factorials $k(k-1)\\cdots(k-m+1)$' % (L(P), parts)),
                node('Each one cancels the start of $k!$: $\\sum_{k} \\frac{k(k-1)\\cdots(k-m+1)}{k!} z^k = z^m e^{z}$, here with $z = %s$' % L(z)),
                node('So the sum is $%s$' % L(v))], v
    return None


def geometric(f, k, lo, hi):
    for z in bases(f, k) - {1}:
        c = sp.simplify(f / z**k)
        if c.has(k):
            continue
        if hi == sp.oo:
            v = sp.simplify(c * z**lo / (1 - z))
            return [node('A geometric series with ratio $%s$: $\\sum_{k \\ge %s} %s = \\frac{%s}{1 - %s} = %s$' % (
                L(z), L(lo), L(f), L(c * z**lo), L(z), L(v)))], v
        v = sp.simplify(c * (z**(hi + 1) - z**lo) / (z - 1))
        return [node('A finite geometric sum with ratio $%s$: $\\frac{%s\\left(%s^{%s} - %s^{%s}\\right)}{%s - 1} = %s$' % (
            L(z), L(c), L(z), L(hi + 1), L(z), L(lo), L(z), L(v)))], v
    return None


def power_sums(f, k, lo, hi):
    if hi == sp.oo or not f.is_polynomial(k) or lo not in (0, 1):
        return None
    P = sp.Poly(sp.expand(f), k)
    if P.degree() > 4:
        return None
    n = hi
    rows, total = [], 0
    for (m,), c in sorted(P.terms()):
        s = sp.factor(sp.summation(k**m, (k, 1, n))) + (1 if m == 0 and lo == 0 else 0)
        rows.append(node('$\\sum_{k=%s}^{%s} k^{%d} = %s$' % (L(lo), L(n), m, L(s))))
        total += c * s
    v = sp.factor(sp.expand(total))
    return [node('Expand: $%s = %s$, and use the power sums' % (L(f), L(P.as_expr())), rows), node('Combine: $%s$' % L(v))], v


def binomial_sum(f, k, lo, hi):
    if lo != 0:
        return None
    n = sp.Wild('n', exclude=[k])
    z = sp.Wild('z', exclude=[k])
    hit = f.match(sp.binomial(n, k) * z**k)
    if hit and hi == hit[n] and hit[z] != 1:
        v = (1 + hit[z])**hit[n]
        return [node('By the binomial theorem, $\\sum_{k=0}^{%s} \\binom{%s}{k} z^k = (1 + z)^{%s}$; here $z = %s$, so the sum is $%s$' % (
            L(hit[n]), L(hit[n]), L(hit[n]), L(hit[z]), L(sp.simplify(v))))], sp.simplify(v)
    hit = f.match(k * sp.binomial(n, k))
    if hit and hi == hit[n]:
        v = hit[n] * 2**(hit[n] - 1)
        return [node('Use $k\\binom{%s}{k} = %s\\binom{%s}{k-1}$' % (L(hit[n]), L(hit[n]), L(hit[n] - 1))),
                node('By the binomial theorem the sum of $\\binom{%s}{j}$ over all $j$ is $2^{%s}$, so the sum is $%s$' % (L(hit[n] - 1), L(hit[n] - 1), L(v)))], v
    hit = f.match(sp.binomial(n, k))
    if hit and hi == hit[n]:
        v = 2**hit[n]
        return [node('By the binomial theorem, $(1 + 1)^{%s} = \\sum_{k=0}^{%s} \\binom{%s}{k} = %s$' % (L(hit[n]), L(hit[n]), L(hit[n]), L(v)))], v
    return None


def telescoping(f, k, lo):
    if not f.is_rational_function(k):
        return None
    A = sp.apart(sp.together(f), k)
    terms = sp.Add.make_args(A)
    if len(terms) < 2:
        return None
    for t in terms:
        num, den = sp.fraction(sp.factor(t))
        if num.has(k) or not den.has(k):
            return None
    N = sp.Symbol('N', integer=True, positive=True)
    S = sp.simplify(sp.expand_func(sp.summation(A, (k, lo, N))))
    if S.has(sp.harmonic, sp.polygamma, sp.Sum, sp.zeta, sp.gamma, sp.Piecewise):
        return None
    v = sp.limit(S, N, sp.oo)
    if not v.is_finite:
        return None
    return [node('Split into partial fractions: $%s = %s$' % (L(f), L(A))),
            node('In the partial sum up to $N$ the terms cancel in pairs (the sum telescopes), leaving $S_N = %s$' % L(S)),
            node('Let $N \\to \\infty$: $%s$' % L(v))], v


def mixed(f, k, lo):
    """Partial fractions with 1/k^p terms (zeta values) and simple terms that telescope."""
    if lo != 1 or not f.is_rational_function(k):
        return None
    A = sp.apart(sp.together(f), k)
    zeta_part, rest = 0, 0
    for term in sp.Add.make_args(A):
        c, r = term.as_independent(k)
        num, den = sp.fraction(r)
        if num.has(k):
            return None
        if den.is_Pow and den.base == k and den.exp > 1:
            zeta_part += term
        else:
            rest += term
    if zeta_part == 0 or rest == 0:
        return None
    rows, zv = [], 0
    for term in sp.Add.make_args(zeta_part):
        c, r = term.as_independent(k)
        m = sp.fraction(r)[1].exp
        z = zeta_even(int(m)) if m % 2 == 0 else sp.zeta(m)
        zv += c * z
        rows.append('$\\sum \\frac{1}{k^{%s}} = %s$' % (L(m), L(z)))
    N = sp.Symbol('N', integer=True, positive=True)
    S = sp.simplify(sp.expand_func(sp.summation(rest, (k, 1, N))))
    if S.has(sp.harmonic, sp.polygamma, sp.Sum, sp.zeta):
        return None
    tv = sp.limit(S, N, sp.oo)
    if not tv.is_finite:
        return None
    v = sp.simplify(zv + tv)
    return [node('Split into partial fractions: $%s = %s$' % (L(f), L(A))),
            node('The powers of $k$ give zeta values: ' + ', '.join(rows)),
            node('The other terms telescope: their partial sum is $%s$, which tends to $%s$' % (L(S), L(tv))),
            node('Together: $%s$' % L(v))], v


def psi_terms(shifts):
    """-sum w psi(1 + a), written out without evaluating psi."""
    out = ''
    for w, a in shifts:
        c = -w
        sign = '-' if c.could_extract_minus_sign() else '+'
        c = abs(c) if c.is_number else (-c if sign == '-' else c)
        out += ' %s %s\\psi\\left(%s\\right)' % (sign, '' if c == 1 else L(c) + '\\,', L(1 + a))
    out = out.strip()
    return out[2:] if out.startswith('+ ') else out


def digamma_sum(f, k, lo):
    """Partial fractions with linear denominators: sum_k (1/(k + a) - 1/(k + b)) = psi(1 + b) - psi(1 + a)."""
    if not f.is_rational_function(k):
        return None
    A = sp.apart(sp.together(f), k)
    terms = sp.Add.make_args(A)
    if len(terms) < 2:
        return None
    shifts = []
    for t in terms:
        num, den = sp.fraction(sp.factor(t))
        if num.has(k) or sp.degree(den, k) != 1:
            return None
        c, d = sp.Poly(den, k).all_coeffs()
        shifts.append((sp.simplify(num / c), sp.simplify(d / c + lo - 1)))     # A / (k' + a) with k' counted from 1
    if sp.simplify(sum(w for w, _ in shifts)) != 0:
        return None
    v = sp.simplify(sp.expand_func(-sum(w * sp.polygamma(0, 1 + a) for w, a in shifts)))
    if v.has(sp.polygamma):
        return None
    j = sp.Symbol('j')
    return [node('Split into partial fractions: $%s = %s$' % (L(f), L(A))),
            node('The coefficients add up to zero, so the sum converges, and $\\sum_{j \\ge 1} \\left(\\frac{1}{j + a} - \\frac{1}{j + b}\\right) = \\psi(1 + b) - \\psi(1 + a)$, with the digamma function $\\psi$: the sum is $%s$' % psi_terms(shifts)),
            node('Gauss\'s formula gives $\\psi$ at fractions in closed form: %s, so the sum is $%s$' % (
                ', '.join('$\\psi(%s) = %s$' % (L(1 + a), L(sp.simplify(sp.expand_func(sp.polygamma(0, 1 + a))))) for _, a in shifts), L(v)))], v


def sum_steps(p, a):
    d = p.data
    f, k, lo, hi = to_sympy(d['f']), d['x'], d['a'], d['b']
    routes = [lambda: binomial_sum(f, k, lo, hi), lambda: power_sums(f, k, lo, hi), lambda: geometric(f, k, lo, hi)]
    if hi == sp.oo:
        routes += [lambda: zeta_sum(f, k, lo), lambda: beta_sum(f, k, lo), lambda: known_sum(f, k, lo), lambda: derived_geometric(f, k, lo), lambda: exponential(f, k, lo), lambda: telescoping(f, k, lo),
                   lambda: mixed(f, k, lo), lambda: digamma_sum(f, k, lo)]
    from .worked_sums import ROUTES
    from .closed import arctan_sum, eta_sum, harmonic_sum, poly_geometric, to_n
    from .worked_more import SUMS
    routes += [(lambda h: lambda: h(f, k, lo, hi))(h) for h in ROUTES + SUMS + [arctan_sum, harmonic_sum, to_n, poly_geometric, eta_sum]]
    for h in routes:
        try:
            r = h()
        except Exception:
            r = None
        if r and close(r[1], a.value, p):
            return r[0]
    return None


# --- Laplace transforms

def lap(f, t, s, depth=0):
    """(nodes, F) for the Laplace transform of f(t), by the table, linearity and the shift rules."""
    if depth > 5:
        return None
    if not f.has(t):
        return [node('$\\mathcal{L}\\{%s\\} = \\frac{%s}{%s}$' % (L(f), L(f), L(s)))], f / s
    if f.is_Add:
        parts = [lap(g, t, s, depth + 1) for g in f.args]
        if any(q is None for q in parts):
            return None
        F = sp.Add(*[q[1] for q in parts])
        return [node('The transform is linear: transform term by term', [m for q in parts for m in q[0]])], F
    c, g = f.as_independent(t, as_Add=False)
    if c != 1:
        r = lap(g, t, s, depth + 1)
        if not r:
            return None
        if len(r[0]) == 1 and not r[0][0]['s']:
            return [node('$%s$ times: %s' % (L(c), r[0][0]['t'][0].lower() + r[0][0]['t'][1:]))], c * r[1]
        return [node('Take out the constant $%s$' % L(c), r[0])], c * r[1]
    fs = sp.Mul.make_args(f)
    on = [u for u in fs if isinstance(u, sp.Heaviside) and u.args[0].is_polynomial(t) and sp.degree(u.args[0], t) == 1 and sp.expand(u.args[0]).coeff(t) == 1]
    if on and (-on[0].args[0].subs(t, 0)).is_positive:              # switched on at t = c: the second shift rule
        c = -on[0].args[0].subs(t, 0)
        rest = sp.Mul(*[u for u in fs if u is not on[0]])
        g = sp.expand(rest.subs(t, t + c))
        r = lap(g, t, s, depth + 1)
        if not r:
            return None
        F = sp.exp(-c * s) * r[1]
        say = 'The step $\\theta(t - %s)$ switches on at $t = %s$. ' % (L(c), L(c))
        say += 'Write the rest in terms of $t - %s$: $%s = g(t - %s)$ with $g(t) = %s$' % (L(c), L(rest), L(c), L(g)) if rest != 1 else 'Alone it is $\\theta(t - %s) \\cdot 1$' % L(c)
        return [node(say)] + r[0] + [node('A delay by $%s$ multiplies the transform by $e^{-%s s}$: $%s$' % (L(c), L(c), L(F)))], F
    ex = [u for u in fs if isinstance(u, sp.exp) and sp.degree(u.args[0], t) == 1 and u.args[0].is_polynomial(t)]
    if ex and len(fs) > 1:
        e = ex[0]
        b = sp.expand(e.args[0]).coeff(t)
        rest = sp.Mul(*[u for u in fs if u is not e])
        r = lap(rest, t, s, depth + 1)
        if not r:
            return None
        F = r[1].subs(s, s - b)
        return r[0] + [node('Multiplying by $e^{%s}$ shifts $s$ to $%s$: $%s$' % (L(b * t), L(s - b), L(F)))], F
    pw = [u for u in fs if (u == t or u.is_Pow and u.base == t and u.exp.is_Integer and u.exp > 0)]
    if pw and len(fs) > 1:
        m = 1 if pw[0] == t else int(pw[0].exp)
        rest = sp.Mul(*[u for u in fs if u is not pw[0]])
        r = lap(rest, t, s, depth + 1)
        if not r:
            return None
        F = sp.simplify((-1)**m * sp.diff(r[1], s, m))
        text = 'Multiplying by $%s$ means $(-1)^{%d} \\frac{d^{%d}}{ds^{%d}}$ of the transform: $%s$' % (L(pw[0]), m, m, m, L(F))
        return r[0] + [node(text.replace('d^{1}', 'd').replace('ds^{1}', 'ds').replace('(-1)^{1}', '-'))], F
    if f == t or f.is_Pow and f.base == t and not f.exp.has(t):
        r = sp.Integer(1) if f == t else f.exp
        if r.is_number and r > -1:
            F = sp.simplify(sp.gamma(r + 1) / s**(r + 1))
            rule = 'n!/s^{n+1}' if r.is_Integer else '\\Gamma(r+1)/s^{r+1}'
            return [node('From the table of transforms, $\\mathcal{L}\\{t^{%s}\\} = %s$: $%s$' % ('n' if r.is_Integer else 'r', rule, L(F)))], F
        return None
    if isinstance(f, sp.exp) and sp.degree(f.args[0], t) == 1:
        b = sp.expand(f.args[0]).coeff(t)
        F = 1 / (s - b)
        return [node('From the table of transforms, $\\mathcal{L}\\{e^{bt}\\} = \\frac{1}{s - b}$: $%s$' % L(F))], F
    for fn, rule, val in ((sp.sin, '\\frac{b}{s^2 + b^2}', lambda b: b / (s**2 + b**2)), (sp.cos, '\\frac{s}{s^2 + b^2}', lambda b: s / (s**2 + b**2)),
                          (sp.sinh, '\\frac{b}{s^2 - b^2}', lambda b: b / (s**2 - b**2)), (sp.cosh, '\\frac{s}{s^2 - b^2}', lambda b: s / (s**2 - b**2))):
        if isinstance(f, fn) and f.args[0].is_polynomial(t) and sp.degree(f.args[0], t) == 1 and f.args[0].subs(t, 0) == 0:
            b = sp.expand(f.args[0]).coeff(t)
            F = val(b)
            return [node('From the table of transforms, $\\mathcal{L}\\{\\%s bt\\} = %s$ with $b = %s$: $%s$' % (fn.__name__, rule, L(b), L(F)))], F
    if f.is_Pow and f.exp.is_Integer and 1 < f.exp <= 6 and isinstance(f.base, (sp.sin, sp.cos, sp.sinh, sp.cosh)):
        lin = reduce_power(f, t)
        if lin is not None:
            r = lap(lin, t, s, depth + 1)
            if r:
                return [node('Reduce the power to single angles: $%s = %s$' % (L(f), L(lin)))] + r[0], r[1]
    if isinstance(f, sp.log) and f.args[0] == t:
        F = -(sp.EulerGamma + sp.log(s)) / s
        return [node('From the table of transforms, $\\mathcal{L}\\{\\ln t\\} = -\\frac{\\gamma + \\ln s}{s}$, with Euler\'s constant $\\gamma$')], F
    if isinstance(f, sp.besselj) and f.args[1] == t and f.args[0].is_Integer and f.args[0] >= 0:
        n = f.args[0]
        F = (sp.sqrt(s**2 + 1) - s)**n / sp.sqrt(s**2 + 1)
        return [node('From the table of transforms, $\\mathcal{L}\\{J_n(t)\\} = \\frac{\\left(\\sqrt{s^2 + 1} - s\\right)^n}{\\sqrt{s^2 + 1}}$ with $n = %s$: $%s$' % (L(n), L(F)))], F
    num, den = sp.fraction(f)
    if den == t and num.has(t) and num.subs(t, 0) == 0:
        r = lap(num, t, s, depth + 1)
        if not r:
            return None
        u = sp.Symbol('u', positive=True)
        F = sp.simplify(sp.integrate(r[1].subs(s, u), (u, s, sp.oo), conds='none'))
        if F.has(sp.Integral) or not F.is_finite and F.is_finite is not None:
            return None
        return r[0] + [node('Dividing by $t$ means integrating the transform from $s$ to $\\infty$: $\\int_{%s}^{\\infty} %s\\,du = %s$' % (
            L(s), L(r[1].subs(s, u)), L(F)))], F
    return None


def reduce_power(f, t):
    """sin^n(bt) etc. as a sum of single angles: write with exponentials and pair e^{mbt} with e^{-mbt}."""
    b = f.base.args[0]
    if not (b.is_polynomial(t) and sp.degree(b, t) == 1 and b.subs(t, 0) == 0):
        return None
    hyper = isinstance(f.base, (sp.sinh, sp.cosh))
    X = sp.Symbol('X')
    g = sp.expand(f.rewrite(sp.exp).subs(sp.exp(sp.I * b), X).subs(sp.exp(b), X).subs(sp.exp(-sp.I * b), 1 / X).subs(sp.exp(-b), 1 / X))
    g = sp.expand(g.subs(sp.exp(sp.I * b), X))
    if g.has(t):
        return None
    c = {}
    for term in sp.Add.make_args(g):
        k, m = term.as_independent(X)
        m = 0 if m == 1 else (1 if m == X else m.exp if m.is_Pow and m.base == X else None)
        if m is None:
            return None
        c[m] = c.get(m, 0) + k
    out = c.get(0, 0)
    for m in sorted(k for k in c if k > 0):
        p, q = c.get(m, 0), c.get(-m, 0)
        if hyper:
            out += (p + q) * sp.cosh(m * b) + (p - q) * sp.sinh(m * b)
        else:
            out += sp.simplify(p + q) * sp.cos(m * b) + sp.simplify(sp.I * (p - q)) * sp.sin(m * b)
    out = sp.expand(out)
    return out if out.has(t) and not out.has(sp.I) else None


def laplace_steps(p, a):
    d = p.data
    if d.get('kind') != 'laplace':
        return None
    r = lap(to_sympy(d['f0']), d['x'], d['s'])
    if not r or not close(r[1], a.value, p):
        from .laprules import periodic
        try:
            r = periodic(to_sympy(d['f0']), d['x'], d['s'])
        except Exception:
            r = None
        if not r or not close(r[1], a.value, p):
            return None
        return r[0]
    return r[0] + [node('So $\\mathcal{L}\\{f\\}(%s) = %s$' % (L(d['s']), L(sp.simplify(r[1]))))]


def ilap_term(T, s, t):
    """(text, f) for one partial fraction."""
    num, den = sp.fraction(sp.factor(T))
    k, den = den.as_independent(s, as_Add=False)            # 2 s^2 below: the 2 goes to the numerator
    num = num / k
    c = num if not num.has(s) else None
    base, n = (den.base, int(den.exp)) if den.is_Pow and den.exp.is_Integer else (den, 1)
    if sp.degree(base, s) == 1 and c is not None:
        lead = sp.Poly(base, s).all_coeffs()
        aa = -lead[1] / lead[0]
        c = c / lead[0]**n
        f = c * t**(n - 1) * sp.exp(aa * t) / sp.factorial(n - 1)
        if aa == 0:
            return '$\\frac{1}{s^{n}} \\to \\frac{t^{n-1}}{(n-1)!}$ with $n = %d$: $%s \\to %s$' % (n, L(T), L(f)), f
        return '$\\frac{1}{(s - a)^{n}} \\to \\frac{t^{n-1} e^{at}}{(n-1)!}$ with $a = %s$, $n = %d$: $%s \\to %s$' % (L(aa), n, L(T), L(f)), f
    if sp.degree(base, s) == 2 and n == 2 and sp.degree(num, s) <= 1:
        A2, B, C = sp.Poly(base, s).all_coeffs()
        if B != 0:
            return None
        w = sp.sqrt(C / A2)
        P = sp.Poly(num, s)
        p1, p0 = (P.all_coeffs() if P.degree() == 1 else [0, P.all_coeffs()[0]])
        p1, p0 = p1 / A2**2, p0 / A2**2
        f = p0 * (sp.sin(w * t) - w * t * sp.cos(w * t)) / (2 * w**3) + p1 * t * sp.sin(w * t) / (2 * w)
        return ('From the table of transforms, $\\frac{1}{(s^2 + \\omega^2)^2} \\to \\frac{\\sin \\omega t - \\omega t \\cos \\omega t}{2\\omega^3}$ and $\\frac{s}{(s^2 + \\omega^2)^2} \\to \\frac{t \\sin \\omega t}{2\\omega}$, with $\\omega = %s$: $%s \\to %s$' % (
            L(w), L(T), L(sp.simplify(f)))), f
    if sp.degree(base, s) == 2 and n == 1 and sp.degree(num, s) <= 1:
        A2, B, C = sp.Poly(base, s).all_coeffs()
        h = B / (2 * A2)
        w2 = sp.simplify(C / A2 - h**2)
        if w2.is_positive is False or w2 == 0:
            return None
        w = sp.sqrt(w2)
        P = sp.Poly(num, s)
        p1, p0 = (P.all_coeffs() if P.degree() == 1 else [0, P.all_coeffs()[0]])
        p1, p0 = p1 / A2, p0 / A2
        cc, ss = p1, (p0 - p1 * h) / w
        f = sp.exp(-h * t) * (cc * sp.cos(w * t) + ss * sp.sin(w * t))
        if h == 0:
            return ('Use $\\frac{s}{s^2 + \\omega^2} \\to \\cos \\omega t$ and $\\frac{\\omega}{s^2 + \\omega^2} \\to \\sin \\omega t$ with $\\omega = %s$: $%s \\to %s$' % (
                L(w), L(T), L(sp.simplify(f)))), f
        return ('Complete the square, $%s = (s %s)^2 + %s$, and use $\\frac{s - a}{(s-a)^2 + \\omega^2} \\to e^{at}\\cos \\omega t$, $\\frac{\\omega}{(s-a)^2 + \\omega^2} \\to e^{at}\\sin \\omega t$: $%s \\to %s$' % (
            L(base / A2), ('+ ' + L(h)) if not h.could_extract_minus_sign() else ('- ' + L(-h)), L(w2), L(T), L(sp.simplify(f)))), f
    return None


def power_of_s(F, s, t):
    """c / (s - a)^p with p not a whole number: t^{p-1} e^{at} / Gamma(p)."""
    c, rest = F.as_independent(s, as_Add=False)
    if not (rest.is_Pow and rest.exp.is_number and rest.exp.is_negative and not rest.exp.is_Integer):
        return None
    base, q = rest.base, -rest.exp
    if not (base.is_polynomial(s) and sp.degree(base, s) == 1 and sp.Poly(base, s).LC() == 1):
        return None
    aa = -base.subs(s, 0)
    f = sp.simplify(c * t**(q - 1) * sp.exp(aa * t) / sp.gamma(q))
    rule = '\\frac{1}{s^{p}} \\to \\frac{t^{p-1}}{\\Gamma(p)}' if aa == 0 else '\\frac{1}{(s - a)^{p}} \\to \\frac{t^{p-1} e^{at}}{\\Gamma(p)}'
    return [node('From the table of transforms, $%s$ for any $p > 0$ (the transform of $t^{p-1}$ is $\\Gamma(p)/s^{p}$)%s, with $p = %s$: $%s \\to %s$' % (
        rule, ' and the shift in $s$' if aa != 0 else '', L(q), L(F), L(f)))], f


def ilaplace_steps(p, a, raw=False):
    d = p.data
    F, s, t = to_sympy(d['F']), d['s'], d['t']
    terms = sp.Add.make_args(sp.expand(F))
    if len(terms) > 1 and any(u.has(sp.exp) for u in terms):          # delayed terms: one at a time
        parts = []
        for T in terms:
            q = type(p)(p.type, '', dict(d, F=T), p.letters, p.conditions, p.assumed)
            r = ilaplace_steps(q, None, raw=True)
            if not r:
                return None
            parts.append(r)
        f = sum(r[1] for r in parts)
        ns = [node('The inverse is linear: invert term by term', [node('$%s$' % L(T), r[0]) for T, r in zip(terms, parts)])]
        if raw:
            return ns, f
        ns.append(node('So $f(%s) = %s$' % (L(t), L(a.value))))
        return ns if close(f, a.value, p) else None
    frac = power_of_s(F, s, t)
    if frac:
        if raw:
            return frac
        return frac[0] if close(frac[1], a.value, p) else None
    shift = [u for u in sp.Mul.make_args(F) if isinstance(u, sp.exp) and sp.degree(u.args[0], s) == 1 and u.args[0].subs(s, 0) == 0]
    if shift:
        c = -sp.expand(shift[0].args[0]).coeff(s)
        G = sp.Mul(*[u for u in sp.Mul.make_args(F) if u is not shift[0]])
        q = type(p)(p.type, '', dict(d, F=G), p.letters, p.conditions, p.assumed)
        inner = ilaplace_steps(q, None, raw=True)
        if not inner:
            return None
        g = inner[1]
        f = sp.Heaviside(t - c) * g.subs(t, t - c)
        ns = [node('First invert $g$, the transform without the factor $e^{%s}$' % L(-c * s), inner[0]),
              node('The factor $e^{-cs}$ delays $g$ by $c = %s$: $f(%s) = \\theta(%s)\\,g(%s) = %s$, where $\\theta$ is the unit step' % (L(c), L(t), L(t - c), L(t - c), L(f)))]
        if raw:
            return ns, f
        return ns if close(f, a.value, p) else None
    if not F.is_rational_function(s):
        from .laprules import by_derivative
        try:
            r = by_derivative(F, s, t)
        except Exception:
            r = None
        if not r:
            return None
        if raw:
            return r
        return r[0] if close(r[1], a.value, p) else None
    A = sp.apart(sp.factor(F), s, full=False)
    terms = sp.Add.make_args(A)
    rows, total = [], 0
    for T in terms:
        r = ilap_term(T, s, t)
        if r is None:
            return None
        rows.append(node(r[0]))
        total += r[1]
    ns = ([node('Split into partial fractions: $%s = %s$' % (L(F), L(A)))] if len(terms) > 1 else []) + \
         [node('Invert each fraction with the table of transforms', rows) if len(rows) > 1 else rows[0]]
    if raw:
        return ns, sp.simplify(total)
    ns.append(node('So $f(%s) = %s$' % (L(t), L(sp.simplify(total)))))
    return ns if close(total, a.value, p) else None
