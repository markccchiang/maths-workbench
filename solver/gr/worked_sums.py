"""More worked steps for sums: finite sums with k z^k, k^m binom(n, k) z^k, finite sums of sines and cosines,
1/(k^2 + a^2) by the expansion of coth, Fourier series from ln(1 - e^{i theta}), Li_2(1/2), and every m-th term
of the exponential series by the roots of unity. Each route returns (nodes, value) or None."""
import sympy as sp

from .worked import L, node


def lin(e, k):
    """e = c k: c, else None."""
    c = sp.simplify(e / k)
    return None if c.has(k) or c == 0 else c


def plus(terms):
    """LaTeX terms joined with + or -, leaving out zeros."""
    out = ''
    for t in terms:
        if t in ('0', ''):
            continue
        out += t if not out else (' ' + t if t.startswith('-') else ' + ' + t)
    return out


def finite_kz(f, k, lo, hi):
    """sum_{k=lo}^{n} (a k + b) z^k: subtract z times the sum from the sum, and the rest is geometric."""
    if hi == sp.oo:
        return None
    from .worked_series import bases
    for z in bases(f, k) - {1, -1}:
        P = sp.simplify(f / z**k)
        if P.has(z) and z.free_symbols & P.free_symbols or not P.is_polynomial(k) or sp.degree(P, k) != 1:
            continue
        a, b = sp.Poly(P, k).all_coeffs()
        n = hi
        G = z**(lo + 1) * (1 - z**(n - lo)) / (1 - z)                      # sum_{k=lo+1}^{n} z^k
        mine = sp.simplify((P.subs(k, lo) * z**lo + a * G - P.subs(k, n) * z**(n + 1)) / (1 - z))
        return [node('Call the sum $S$. Then $S - %s S = \\sum_{k=%s}^{%s} %s - \\sum_{k=%s}^{%s} %s$: the terms with the same power of $%s$ '
                     'differ by $%s$, which leaves the first and last terms and a geometric sum' % (
                         L(z), L(lo), L(n), L(f), L(lo + 1), L(n + 1), L(P.subs(k, k - 1) * z**k), L(z), L(a * z**k))),
                node('$(1 - %s) S = %s = %s$' % (
                    L(z), plus([L(P.subs(k, lo) * z**lo), (L(a) if a != 1 else '') + '\\sum_{k=%s}^{%s} %s^k' % (L(lo + 1), L(n), L(z)), L(-P.subs(k, n) * z**(n + 1))]),
                    plus([L(P.subs(k, lo) * z**lo), L(sp.factor(a * G)), L(-P.subs(k, n) * z**(n + 1))]))),
                node('Divide by $1 - %s$: $S = %s$' % (L(z), L(sp.factor(mine))))], mine
    return None


def binomial_power(f, k, lo, hi):
    """k^m binom(n, k) z^k: apply t d/dt m times to (1 + t)^n, then put t = z."""
    if lo != 0:
        return None
    n, z, m = sp.Wild('n', exclude=[k]), sp.Wild('z', exclude=[k]), sp.Wild('m', exclude=[k])
    hit = f.match(k**m * sp.binomial(n, k) * z**k) or f.match(k**m * sp.binomial(n, k))
    if not hit or hi != hit[n] or not (hit[m].is_Integer and 1 <= hit[m] <= 3):
        return None
    N, M, Z = hit[n], int(hit[m]), hit.get(z, sp.Integer(1))
    t = sp.Symbol('t')
    F, rows = (1 + t)**N, []
    for j in range(1, M + 1):
        F = sp.factor(sp.expand(t * sp.diff(F, t)))
        rows.append(node('$\\sum_k k^{%d} \\binom{%s}{k} t^k = t \\frac{d}{dt}\\left(\\ldots\\right) = %s$' % (j, L(N), L(F))))
    v = sp.factor(sp.simplify(F.subs(t, Z)))
    return [node('Start from $(1 + t)^{%s} = \\sum_{k=0}^{%s} \\binom{%s}{k} t^k$. Each $t \\frac{d}{dt}$ multiplies the $k$-th term by $k$' % (
                L(N), L(N), L(N)), rows),
            node('Put $t = %s$: $%s$' % (L(Z), L(v)))], v


def trig_finite(f, k, lo, hi):
    """sum of cos(k theta) or sin(k theta): multiply by 2 sin(theta/2), and the sum telescopes."""
    if hi == sp.oo:
        return None
    c, rest = f.as_independent(k, as_Add=False)
    if not isinstance(rest, (sp.sin, sp.cos)):
        return None
    th = lin(rest.args[0], k)
    if th is None:
        return None
    n, h = hi, th / 2
    if isinstance(rest, sp.cos):
        ident = '2 \\sin\\tfrac{\\theta}{2} \\cos k\\theta = \\sin\\left(k + \\tfrac{1}{2}\\right)\\theta - \\sin\\left(k - \\tfrac{1}{2}\\right)\\theta'
        top = sp.sin((2 * n + 1) * h) - sp.sin((2 * lo - 1) * h)
    else:
        ident = '2 \\sin\\tfrac{\\theta}{2} \\sin k\\theta = \\cos\\left(k - \\tfrac{1}{2}\\right)\\theta - \\cos\\left(k + \\tfrac{1}{2}\\right)\\theta'
        top = sp.cos((2 * lo - 1) * h) - sp.cos((2 * n + 1) * h)
    v = c * top / (2 * sp.sin(h))
    return [node('Use $%s$, here with $\\theta = %s$: multiplied by $2 \\sin %s$, the sum telescopes' % (ident, L(th), L(h))),
            node('Only the outer terms are left: $2 \\sin %s \\cdot \\sum_{k=%s}^{%s} %s = %s$' % (L(h), L(lo), L(n), L(rest), L(top))),
            node('So, where $\\sin %s \\ne 0$, the sum is $%s$' % (L(h), L(v)))], v


def coth_sum(f, k, lo, hi):
    """c / (k^2 + a^2) and (-1)^k c / (k^2 + a^2): the partial fractions of pi coth(pi a) and pi csch(pi a)."""
    if hi != sp.oo or lo not in (0, 1):
        return None
    sign = 1
    g = f
    if f.has((-1)**k):
        g = sp.simplify(f / (-1)**k)
        sign = -1
    num, den = sp.fraction(sp.together(g))
    if num.has(k) or not den.is_polynomial(k) or sp.degree(den, k) != 2:
        return None
    A, B, C = sp.Poly(den, k).all_coeffs()
    if B != 0 or not (C / A).is_positive:
        return None
    c, a = num / A, sp.sqrt(C / A)
    pa = sp.pi * a
    if sign == 1:
        S1 = (pa * sp.coth(pa) - 1) / (2 * a**2)
        expansion = '\\pi \\coth \\pi a = \\frac{1}{a} + \\sum_{k \\ge 1} \\frac{2a}{k^2 + a^2}'
    else:
        S1 = (pa * sp.csch(pa) - 1) / (2 * a**2)
        expansion = '\\frac{\\pi}{\\sinh \\pi a} = \\frac{1}{a} + \\sum_{k \\ge 1} \\frac{(-1)^k\\,2a}{k^2 + a^2}'
    v = sp.simplify(c * (S1 + (1 / a**2 if lo == 0 else 0)))
    return [node('Use the partial-fraction expansion $%s$ (the poles of the left side are at $a = \\pm i k$), here with $a = %s$' % (expansion, L(a))),
            node('Solve for the sum: $\\sum_{k \\ge 1} %s = %s$' % (L(sign**k * 1 / (k**2 + a**2) if sign == 1 else (-1)**k / (k**2 + a**2)), L(S1))),
            node('%sSo the sum is $%s$' % ('Add the $k = 0$ term $%s$. ' % L(c / a**2) if lo == 0 else '', L(v)))], v


def log_fourier(f, k, lo, hi):
    """sin(k theta)/k and cos(k theta)/k from k = 1: the imaginary and real parts of -ln(1 - e^{i theta})."""
    if hi != sp.oo or lo != 1:
        return None
    c, rest = f.as_independent(k, as_Add=False)
    tr = [u for u in sp.Mul.make_args(rest) if isinstance(u, (sp.sin, sp.cos))]
    if len(tr) != 1 or sp.simplify(rest * k / tr[0]) != 1:
        return None
    th = lin(tr[0].args[0], k)
    if th is None:
        return None
    if isinstance(tr[0], sp.sin):
        v, part = c * (sp.pi - th) / 2, 'imaginary'
    else:
        v, part = -c * sp.log(2 * sp.sin(th / 2)), 'real'
    return [node('$\\sum_{k \\ge 1} \\frac{z^k}{k} = -\\ln(1 - z)$; on the unit circle, $z = e^{i %s}$ (for $0 < %s < 2\\pi$), the sum is the %s part' % (
                L(th), L(th), part)),
            node('$1 - e^{i %s} = -2i \\sin\\frac{%s}{2}\\, e^{i %s / 2} = 2 \\sin\\frac{%s}{2}\\, e^{i (%s - \\pi)/2}$, so '
                 '$-\\ln(1 - e^{i %s}) = -\\ln\\left(2 \\sin\\frac{%s}{2}\\right) + i\\,\\frac{\\pi - %s}{2}$' % ((L(th),) * 8)),
            node('Taking the %s part: $%s$' % (part, L(v)))], v


def dilog_half(f, k, lo, hi):
    """z^k / k^2 with z = 1/2: Li_2(1/2) from Euler's reflection formula."""
    if hi != sp.oo or lo != 1:
        return None
    c = sp.simplify(f * k**2 * 2**k)
    if c.has(k) or c == 0:
        return None
    v = c * (sp.pi**2 / 12 - sp.log(2)**2 / 2)
    return [node('The sum $\\sum_{k \\ge 1} \\frac{z^k}{k^2}$ is the dilogarithm $\\operatorname{Li}_2(z)$, here at $z = \\frac{1}{2}$'),
            node("Euler's reflection formula $\\operatorname{Li}_2(z) + \\operatorname{Li}_2(1 - z) = \\frac{\\pi^2}{6} - \\ln z \\ln(1 - z)$ at $z = \\frac{1}{2}$ "
                 'gives $2 \\operatorname{Li}_2\\left(\\tfrac{1}{2}\\right) = \\frac{\\pi^2}{6} - \\ln^2 2$'),
            node('So the sum is $%s$' % L(v))], v


def roots_of_unity(f, k, lo, hi):
    """x^{mk} / (mk)!: average e^{w x} over the m-th roots of unity w, which keeps every m-th term."""
    if hi != sp.oo or lo != 0:
        return None
    for m in (3, 4):
        fac = [u.base if u.is_Pow else u for u in sp.Mul.make_args(f) if isinstance(u, sp.factorial) or u.is_Pow and isinstance(u.base, sp.factorial)]
        if len(fac) != 1 or sp.simplify(fac[0].args[0] - m * k) != 0:
            continue
        rest = sp.simplify(f * fac[0])
        b, e = rest.as_base_exp()
        if b.has(k) or sp.simplify(e - m * k) != 0:
            continue
        x = b
        w = [sp.expand_complex(sp.exp(2 * sp.pi * sp.I * j / m)) for j in range(m)]
        v = 0
        for wj in w:
            re_, im_ = sp.re(wj), sp.im(wj)
            if im_ == 0:
                v += sp.exp(re_ * x)
            elif im_.is_positive:
                v += 2 * sp.exp(re_ * x) * sp.cos(im_ * x)       # e^{(a + ib)x} + e^{(a - ib)x}
        v = v / m
        name = {3: 'cube roots', 4: 'fourth roots'}[m]
        return [node('The average $\\frac{1}{%d} \\sum_{j=0}^{%d} \\omega^{j n}$ over the %s of unity, $\\omega = e^{2\\pi i / %d}$, is 1 when $%d$ divides $n$ '
                     'and 0 otherwise' % (m, m - 1, name, m, m)),
                node('So averaging $e^{\\omega^j %s}$ over $j$ keeps exactly the terms $\\frac{%s^{n}}{n!}$ with $n = %d k$: the sum is $\\frac{1}{%d}\\left(%s\\right)$' % (
                    L(x), L(x), m, m, ' + '.join('e^{%s}' % L(sp.expand_complex(wj) * x) for wj in w))),
                node('Each complex pair $e^{(a \\pm i b) %s}$ adds up to $2 e^{a %s} \\cos b %s$: the sum is $%s$' % (L(x), L(x), L(x), L(v)))], v
    return None


def central_binomial(f, k, lo, hi):
    """c / binom(2k, k): write it as a Beta integral, (2k + 1) int_0^1 t^k (1 - t)^k dt, and sum under the integral."""
    if hi != sp.oo or lo not in (0, 1):
        return None
    c = sp.simplify(f * sp.binomial(2 * k, k))
    if c.has(k) or c == 0:
        return None
    t, u = sp.Symbol('t'), sp.Symbol('u')
    U = t * (1 - t)
    gen = (1 + u) / (1 - u)**2 - (1 if lo == 1 else 0)           # sum_{k >= lo} (2k + 1) u^k
    g = sp.factor(sp.cancel(gen.subs(u, U)))
    v = sp.simplify(c * sp.integrate(g, (t, 0, 1)))
    if v.has(sp.Integral):
        return None
    return [node('$\\frac{1}{\\binom{2k}{k}} = \\frac{k!\\,k!}{(2k)!} = (2k + 1)\\,B(k + 1, k + 1) = (2k + 1) \\int_0^1 t^k (1 - t)^k\\,dt$'),
            node('Sum under the integral, with $u = t(1 - t) \\le \\frac{1}{4}$: $\\sum_{k \\ge %s} (2k + 1) u^k = %s$' % (L(lo), L(sp.factor(gen)))),
            node('So the sum is $%s\\int_0^1 %s\\,dt = %s$' % (L(c) if c != 1 else '', L(g), L(v)))], v


def telescoping_finite(f, k, lo, hi):
    """A finite sum of partial fractions that cancel in pairs."""
    if hi == sp.oo or not f.is_rational_function(k) or not hi.free_symbols:
        return None
    A = sp.apart(sp.together(f), k)
    if len(sp.Add.make_args(A)) < 2 or any(sp.fraction(sp.factor(t))[0].has(k) for t in sp.Add.make_args(A)):
        return None
    v = sp.simplify(sp.expand_func(sp.summation(A, (k, lo, hi))))
    if v.has(sp.harmonic, sp.polygamma, sp.Sum, sp.zeta, sp.gamma, sp.Piecewise):
        return None
    show = lambda j: '\\left(%s\\right)' % ' '.join(('+ ' if i and not L(t).startswith('-') else '') + L(t) for i, t in enumerate(u.subs(k, j) for u in sorted(sp.Add.make_args(A), key=lambda q: L(q).startswith('-'))))
    return [node('Split into partial fractions: $%s = %s$' % (L(f), L(A))),
            node('Write out the sum: $%s + %s + \\dots + %s$. Each negative part cancels a positive one further on (the sum telescopes)' % (show(lo), show(lo + 1), show(hi))),
            node('What is left is $%s$' % L(v))], v


def alternating_line(f, k, lo, hi):
    """sum (-1)^k / (p k + q) = the integral of x^(q-1)/(1 + x^p) from 0 to 1, for whole p and q."""
    if hi != sp.oo or lo != 0:
        return None
    r = sp.simplify(f / (-1)**k)
    num, den = sp.fraction(sp.together(r))
    if num.has(k) or not den.is_polynomial(k) or sp.degree(den, k) != 1:
        return None
    p, q = sp.Poly(den, k).all_coeffs()
    if not (p.is_Integer and q.is_Integer and p > 0 and q > 0):
        return None
    from .worked import antiderivative, ig
    x = sp.Symbol('x')
    g = x**(q - 1) / (1 + x**p)
    ns, G = antiderivative(g, x)
    if ns is None:
        return None
    v = sp.simplify(num * (G.subs(x, 1) - G.subs(x, 0)))
    return [node('Write $\\frac{1}{%s} = \\int_0^1 %s\\,dx$ and add up the geometric series under the integral (Abel\'s theorem allows it): the sum is $%s\\int_0^1 %s\\,dx$' % (
                L(den), L(x**(den - 1)), '' if num == 1 else L(num) + ' ', L(g))),
            node('Find an antiderivative', ns),
            node('Between $0$ and $1$ this gives $%s$' % L(v))], v


def gosper(f, k, lo, hi):
    """Terms that are differences of something alike, f(k) = T(k + 1) - T(k) with T = R f and R rational (Gosper)."""
    from sympy.concrete.gosper import gosper_term
    if hi != sp.oo or not f.has(sp.binomial, sp.factorial, sp.gamma, sp.Pow):
        return None
    R = gosper_term(f, k)
    if R is None:
        return None
    T = sp.factor(R) * f
    at = [sp.gammasimp((sp.combsimp(z) if z.has(sp.binomial, sp.factorial) else z)) for z in (T.subs(k, k + 1) / f, T / f)]
    if sp.simplify(at[0] - at[1] - 1) != 0:
        return None
    shown = sp.factor(sp.gammasimp(sp.factor(R).rewrite(sp.gamma))) * f
    end = sp.limit(sp.gammasimp(T.rewrite(sp.gamma)), k, sp.oo)
    if not end.is_finite:
        return None
    first = sp.simplify(T.subs(k, lo))
    v = sp.simplify(end - first)
    return [node('With $T_{%s} = %s$, each term is a difference: $%s = T_{%s} - T_{%s}$ (divide by the term: both sides are rational functions of $%s$)' % (
                L(k), L(shown), L(f), L(k + 1), L(k), L(k))),
            node('So the sum telescopes: up to $N$ it is $T_{N+1} - T_{%s}$' % L(lo)),
            node('Here $T_{%s} = %s$ and $T_{N+1} \\to %s$ as $N \\to \\infty$, so the sum is $%s$' % (L(lo), L(first), L(end), L(v)))], v


ROUTES = [telescoping_finite, alternating_line, central_binomial, finite_kz, binomial_power, trig_finite, coth_sum, log_fourier, dilog_half, roots_of_unity, gosper]
