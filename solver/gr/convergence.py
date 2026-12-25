"""Does a series converge? decide() finds it with the usual tests, by exact limits, and says which test it used. measure() is
independent of it: it looks at the size of the terms far out, at k near e^20 to e^160, and at sums of neighbouring terms.

Both give 'absolutely', 'conditionally' or 'diverges'; what neither can settle stays open."""
import mpmath as mp
import sympy as sp

from .numeric import build
from .worked import L, node

oo = sp.oo
ABS, COND, DIV = 'absolutely', 'conditionally', 'diverges'
WORDS = {ABS: 'converges absolutely', COND: 'converges conditionally', DIV: 'diverges'}


class Open(Exception):
    """No test settles it."""


def lim(e, k):
    v = sp.limit(e, k, oo)
    if v.has(sp.nan, sp.zoo, sp.AccumBounds, sp.Limit) or v.free_symbols:
        raise Open
    return v


def total(a, k, lo=None):
    return '\\sum %s' % L(a) if lo is None else '\\sum_{%s=%s}^{\\infty} %s' % (L(k), L(lo), L(a))


def smooth(g, k):
    """The same expression with k a positive real number, for limits."""
    t = sp.Symbol(k.name, positive=True)
    return g.subs(k, t), t


def below(b, k):
    """b < 0 far out: (-2 + 1/k)^k is (-1)^k (2 - 1/k)^k"""
    try:
        v = sp.limit(smooth(b, k)[0], sp.Symbol(k.name, positive=True), oo)
    except (NotImplementedError, ValueError, TypeError):
        return False
    return bool(v.is_extended_negative)


def signs(a, k):
    """a = (-1)^k g or g, with g free of changing signs: (True or False, g)."""
    a = sp.powsimp(sp.expand_power_base(sp.sympify(a), force=True))
    flip, rest = False, []
    for q in sp.Mul.make_args(a):
        b, e = q.as_base_exp()
        if e.has(k) and (b.is_number and b.is_negative or b.has(k) and b.is_Mul and b.as_coeff_Mul()[0].is_negative or b.has(k) and below(b, k)):
            e = sp.expand(e)
            m, c = e.coeff(k, 1), e.coeff(k, 0)
            if not m.is_Integer or not c.is_Integer or sp.expand(e - m * k - c) != 0:
                raise Open
            if m % 2:
                flip = not flip
            q = sp.Integer(-1)**c * (-b)**e
        rest.append(q)
    g = sp.Mul(*rest)
    for q in g.atoms(sp.Pow):
        if q.base.is_number and q.base.is_negative and q.exp.has(k):
            raise Open
    return flip, g


def wave(g, k):
    """g = h(k) sin(w k + c) or cos: (h, w, c, the wave), or None."""
    W = [q for q in sp.Mul.make_args(g) if isinstance(q, (sp.sin, sp.cos)) and q.args[0].has(k) and q.args[0].is_polynomial(k) and sp.degree(q.args[0], k) == 1]
    if len(W) != 1:
        return None
    w, c = sp.Poly(W[0].args[0], k).all_coeffs()
    return g / W[0], w, c, W[0]


def quotient(g, k):
    """a_(k+1)/a_k, simplified."""
    return sp.simplify(sp.combsimp(sp.gammasimp(sp.powsimp(sp.expand_func((g.subs(k, k + 1) / g).rewrite(sp.gamma)), force=True))))


def positive(g, k):
    """The sum of g, of one sign far out: (converges?, steps)."""
    if g.is_number:
        return (True, [node('All terms are 0')]) if g == 0 else (False, [node('Term test: the terms are all $%s$ and do not tend to 0, so the sum diverges' % L(g))])
    g, t = smooth(g, k)
    if g.has(sp.sin, sp.cos) and wave(g, t):
        raise Open
    S = L(sp.Symbol(k.name))
    big = g.has(sp.factorial, sp.gamma, sp.binomial) or any(q.exp.has(t) for q in g.atoms(sp.Pow)) or g.has(sp.exp)
    whole = [q for q in sp.Mul.make_args(g) if q.is_Pow and q.base.has(t) and q.exp.has(t)]
    ends = None
    try:
        ends = lim(g, t)
    except (Open, NotImplementedError, ValueError):
        pass
    if ends is not None and ends != 0:
        return False, [node('Term test: $\\lim_{%s \\to \\infty} %s = %s \\ne 0$, so the sum diverges' % (S, L(g), L(ends)))]
    if big:
        steps = []
        if whole and not g.has(sp.factorial, sp.gamma, sp.binomial):                  # (...)^k: the root is shorter
            r = lim(sp.simplify(sp.powdenest(sp.powsimp(sp.Mul(*[sp.powdenest(q**(1 / t), force=True) for q in sp.Mul.make_args(g)])), force=True)), t)
            said, of = 'Root test: $\\lim_{%s \\to \\infty} \\sqrt[%s]{%s} = %s$' % (S, S, L(g), L(r)), r
        else:
            q = quotient(g, t)
            r = lim(q, t)
            said, of = 'Ratio test: $\\left|\\frac{a_{%s+1}}{a_{%s}}\\right| = %s \\to %s$' % (S, S, L(q), L(r)), r
        if of == oo or (of - 1).is_positive:
            return False, [node(said + ', which is larger than 1, so the sum diverges')]
        if (of - 1).is_negative:
            return True, [node(said + ', which is smaller than 1, so the sum converges')]
        if of != 1:
            raise Open
        steps = [node(said + ', which decides nothing')]
    else:
        steps = []
    # how fast, compared with powers: p = lim of -ln g / ln k, for products with factorials by Raabe's quotient
    if big:
        p = lim(sp.simplify(t * (1 - quotient(g, t))), t) if not whole else lim(-sp.expand_log(sp.log(g), force=True) / sp.log(t), t)
    else:
        p = lim(sp.simplify(-t * sp.diff(g, t) / g), t)
    if p == oo:
        return True, steps + [node('The terms tend to 0 faster than every power of $%s$: compare with $\\sum \\frac{1}{%s^{2}}$, so the sum converges' % (S, S))]
    if p == -oo:
        raise Open
    if p < 0:
        return False, steps + [node('Far out $\\left|\\frac{a_{%s+1}}{a_{%s}}\\right|$ is larger than 1, because $%s \\left(1 - \\left|\\frac{a_{%s+1}}{a_{%s}}\\right|\\right) \\to %s$. The terms grow, so the sum diverges' % (S, S, S, S, S, L(p)) if big else 'The terms grow like $%s^{%s}$, so the sum diverges' % (S, L(-p)))]
    if p == 1:
        return harmonic(g, t, steps, S)
    good = bool(p > 1)
    c = None
    try:
        c = lim(sp.simplify(g * t**p), t) if not big else None
    except (Open, NotImplementedError, ValueError):
        pass
    pure = sp.simplify(g * t**p)
    if pure.is_number:
        return good, steps + [node('A $p$-series with $p = %s %s 1$, so the sum %s' % (L(p), '>' if good else '\\le', 'converges' if good else 'diverges'))]
    if c is not None and c != 0 and c.is_finite:
        return good, steps + [node('Limit comparison with $\\sum %s$: $\\lim_{%s \\to \\infty} %s = %s$, a positive number. That is a $p$-series with $p = %s %s 1$, so the sum %s' % (
            L(t**-p), S, L(sp.simplify(g * t**p)), L(c), L(p), '>' if good else '\\le', 'converges' if good else 'diverges'))]
    m = (p + 1) / 2
    return good, steps + [node('The terms go to 0 like $%s^{-%s}$, up to factors that grow or fall more slowly than any power of $%s$. Compare with $\\sum %s$, a $p$-series with $p = %s %s 1$: far out the terms are %s, so the sum %s' % (
        S, L(p) if p.is_Integer or p.is_Symbol else '{%s}' % L(p), S, L(t**-m), L(m), '>' if good else '<', 'smaller' if good else 'larger', 'converges' if good else 'diverges'))]


def harmonic(g, t, steps, S):
    """Like 1/k, up to logarithms."""
    h = sp.simplify(g * t)
    if h.is_number:
        return False, steps + [node('A multiple of the harmonic series $\\sum \\frac{1}{%s}$, which diverges' % S if h != 1 else 'This is the harmonic series, which diverges')]
    c = lim(h, t)
    if c != 0:
        return False, steps + [node('%s the harmonic series $\\sum \\frac{1}{%s}$: $\\lim_{%s \\to \\infty} %s = %s$, so the sum diverges' % (
            'Limit comparison with' if c.is_finite else 'Compare with', S, S, L(h), L(c)))]
    u = sp.Symbol('u', positive=True)
    q = lim(sp.simplify(-sp.log(t) * t * sp.diff(h, t) / h), t)
    if q == 1:
        c = lim(sp.simplify(h * sp.log(t)), t)
        if c == 0:
            raise Open
    good = bool(q > 1)
    z = sp.expand_log(sp.powdenest(h.subs(t, sp.exp(u)), force=True), force=True)
    return good, steps + [node('Integral test, with $u = \\ln %s$: far out $\\int %s\\,d%s = \\int %s\\,du$, and there the integrand behaves like $u^{-%s}$%s, so the integral and the sum %s' % (
        S, L(g), S, L(sp.simplify(z)), L(q), '' if q == 1 or q.is_Integer else ' up to slower factors', 'converge' if good else 'diverge'))]


def falling(h, k):
    """h > 0 decreases to 0 from some place on. Proved from limits of h'/h or of the quotient of neighbours."""
    h, t = smooth(h, k)
    if lim(h, t) != 0:
        return False
    if h.has(sp.factorial, sp.gamma, sp.binomial):
        return bool(lim(sp.simplify(t * (1 - quotient(h, t))), t) > 0)
    d = sp.simplify(-t * sp.diff(h, t) / h)
    p = lim(d, t)
    return bool(p > 0) or p == 0 and bool(lim(sp.simplify(d * sp.log(t)), t) > 0)


def decide(a, k, lo=1):
    """(verdict, steps)"""
    try:
        return _decide(sp.sympify(a), k)
    except (NotImplementedError, ValueError, TypeError, ZeroDivisionError, AttributeError, sp.PolynomialError, RecursionError) as e:
        raise Open from e


def far_sign(g, k):
    """1 or -1 when g has one sign at many places far out."""
    F = build(g)
    with mp.workdps(60):
        s = {int(mp.sign(mp.re(F({k: mp.mpf(n)})))) for n in (10**4, 10**4 + 1, 10**4 + 2, 10**5 + 3, 10**5 + 4, 10**7 + 1, 10**7 + 2, 10**9 + 5)}
    return s.pop() if len(s) == 1 else 0


def polar(a, k):
    """a with every power c^k of a complex number c written |c|^k e^(i k arg c), so that its real and imaginary parts are
    sizes times cosines and sines."""
    return a.replace(lambda q: q.is_Pow and q.base.is_number and q.base.has(sp.I) and q.exp.has(k),
                     lambda q: sp.Abs(q.base) ** q.exp * sp.exp(sp.I * q.exp * sp.arg(q.base)))


def complex_terms(a, k):
    """A sum of complex terms: absolutely if the sum of |a_k| converges; diverges if |a_k| does not tend to 0; otherwise
    by its real and imaginary parts."""
    S = L(sp.Symbol(k.name))
    kp = sp.Symbol(k.name, integer=True, positive=True)    # far out k is positive
    mod = lambda z: sp.sqrt(sp.cancel(sp.expand(z * sp.conjugate(z))))      # |z| as the root of z times its conjugate
    b = polar(a, k).subs(k, kp).replace(lambda q: q.is_Pow and q.base.has(sp.I) and (q.exp.has(kp) or q.exp.is_number), lambda q: mod(q.base) ** q.exp)
    b = sp.Abs(b).replace(lambda q: isinstance(q, sp.Abs) and q.args[0].has(kp), lambda q: mod(q.args[0]))
    b = b.subs(kp, k)
    if b.has(sp.I, sp.Abs, sp.re, sp.im):
        raise Open
    v, steps = _decide(b, k)
    if v == ABS:
        return ABS, [node('Look at the sizes of the terms, $|a_{%s}| = %s$' % (S, L(b)), steps), node('So the sum converges absolutely')]
    T, t = smooth(b, k)
    end = lim(T, t)
    if end != 0:
        return DIV, [node('Term test: the sizes $|a_{%s}| = %s$ tend to $%s$ and not to 0, so the sum diverges' % (S, L(b), L(end)))]
    re, im = (sp.powsimp(q.subs(kp, k), force=True) for q in (sp.re(polar(a, k).subs(k, kp)), sp.im(polar(a, k).subs(k, kp))))
    if re.has(sp.I, sp.re, sp.im) or im.has(sp.I, sp.re, sp.im):
        raise Open
    out = [node('The sizes $|a_{%s}| = %s$ tend to 0, but their sum diverges:' % (S, L(b)), steps)]
    verdicts = []
    for name, q in (('real', re), ('imaginary', im)):
        if q == 0:
            verdicts.append(ABS)
            out.append(node('The %s part of every term is 0' % name))
            continue
        w, ns = _decide(q, k)
        verdicts.append(w)
        out.append(node('The %s parts: $\\sum %s$ %s' % (name, L(q), WORDS[w]), ns))
    if DIV in verdicts:
        return DIV, out + [node('So the sum diverges')]
    return COND, out + [node('Both parts converge, so the sum converges, but not absolutely')]


def _decide(a, k):
    if a == 0:
        return ABS, [node('All terms are 0')]
    if a.has(sp.I):
        return complex_terms(a, k)
    flip, g = signs(a, k)
    W = wave(g, k)
    S = L(sp.Symbol(k.name))
    if W:
        h, w, c, osc = W
        s = far_sign(h, k)
        if not s:
            raise Open
        h *= s
        good, steps = positive(h, k)
        if good:
            return ABS, [node('Compare: $|%s| \\le 1$, so $|a_{%s}| \\le %s$' % (L(osc), S, L(h)))] + steps + [node('So the sum converges absolutely')]
        turn = sp.simplify((w + (sp.pi if flip else 0)) / sp.pi)                          # the angle from term to term, in units of pi
        if turn.is_integer is not False and not turn.is_irrational and sp.N(turn) == round(float(sp.N(turn))) or not falling(h, k):
            raise Open
        double = [node('$\\sum |a_{%s}|$: here $|%s| \\ge %s^{2} = \\frac{1 %s \\cos(%s)}{2}$. The part with the cosine converges (Dirichlet), and $\\frac{1}{2} \\sum %s$ diverges:' % (
            S, L(osc), L(osc), '-' if isinstance(osc, sp.sin) else '+', L(2 * osc.args[0]), L(h)), steps)]
        return COND, [node('Dirichlet test: the sums of $%s$ over neighbouring terms stay bounded%s, and $%s$ decreases to 0. So the sum converges' % (
            ('(-1)^{%s} ' % S if flip else '') + L(osc), ', because the angle is not a multiple of $2\\pi$' , L(h)))] + double + [node('So the sum converges, but not absolutely')]
    s = far_sign(g, k)
    if not s:
        raise Open
    g *= s
    good, steps = positive(g, k)
    if not flip:
        return (ABS if good else DIV), steps + ([node('The terms have one sign far out, so the convergence is absolute')] if good else [])
    if good:
        return ABS, [node('Look at the sizes of the terms: $\\sum %s$' % L(g), steps), node('So the sum converges absolutely')]
    T, t = smooth(g, k)
    try:
        end = lim(T, t)
    except (Open, NotImplementedError, ValueError):
        if not steps[-1]['t'].startswith('Far out'):
            raise
        return DIV, [node('Look at the sizes of the terms, $%s$' % L(g), steps), node('So the terms do not tend to 0, and the sum diverges')]
    if end != 0:
        return DIV, [node('Term test: the sizes $%s$ tend to $%s$ and not to 0, so the sum diverges' % (L(g), L(end)))]
    if not falling(g, k):
        raise Open
    return COND, [node('Alternating series (Leibniz test): the signs alternate, and $%s$ decreases to 0 from some place on. So the sum converges' % L(g)),
                  node('The sum of the sizes, $\\sum %s$:' % L(g), steps), node('So the sum converges, but not absolutely')]


# --- power series

def centred(a, k, x):
    """a = C(k) (x - c)^P(k) exactly, with C free of x and P as in exponent(): (C, c, P)."""
    a = sp.powdenest(sp.expand_power_base(sp.expand_power_exp(sp.sympify(a)), force=True), force=True)
    C, base, power = sp.Integer(1), None, sp.Integer(0)
    for q in sp.Mul.make_args(sp.factor_terms(a)):
        if not q.has(x):
            C *= q
            continue
        b, e = q.as_base_exp()
        if e.has(x) or not b.is_polynomial(x) or sp.degree(b, x) != 1:
            m = sp.Poly(b, x) if b.is_polynomial(x) else None                 # (x^2)^k, (x - 1)^(2 k)
            f = sp.factor_list(b, x) if m is not None else None
            if e.has(x) or f is None or len(f[1]) != 1 or sp.degree(f[1][0][0], x) != 1:
                raise Open
            C *= f[0]**e
            b, e = f[1][0][0], e * f[1][0][1]
        u, v = sp.Poly(b, x).all_coeffs()
        c = sp.simplify(-v / u)
        if c.has(k):                                                       # (x - 1)(2 k - 1)^2/(3 k - 2)^2: the centre moves
            raise Open
        if base is not None and sp.simplify(base - c) != 0:
            raise Open
        C, base, power = C * u**e, c, power + e
    if base is None:
        raise Open
    return sp.powsimp(C), base, exponent(power, k)


def exponent(P, k):
    """P(k), the power of x - c: a polynomial in k with whole coefficients, growing (k, 2 k + 1, k^2)."""
    P = sp.expand(P)
    if not P.is_polynomial(k) or sp.degree(P, k) < 1:
        raise Open
    q = sp.Poly(P, k)
    if not all(c.is_Integer for c in q.all_coeffs()) or q.LC() <= 0:
        raise Open
    return P


def interval(a, k, x):
    """(the set of x, steps, radius, centre)"""
    try:
        C, c, P = centred(a, k, x)
        return around(C, c, P, k, x)
    except (NotImplementedError, ValueError, TypeError, ZeroDivisionError, AttributeError, sp.PolynomialError, RecursionError) as e:
        raise Open from e


def parity(P, k):
    """(-1)^P(k) as (-1)^(j + m k): a polynomial with whole coefficients has the parity of P(0) + (P(1) - P(0)) k."""
    p0, p1 = P.subs(k, 0) % 2, P.subs(k, 1) % 2
    return sp.Integer(-1)**(p0 + (p1 - p0) % 2 * k)


def around(C, c, P, k, x):
    """The power series sum of C(k) (x - c)^P(k): (the set of x, steps, radius, centre)."""
    _, g = signs(C, k)
    s = far_sign(g, k)
    if not s:
        raise Open
    g, t = smooth(g * s, k)
    m = sp.Poly(P, k).LC()
    S, size = L(sp.Symbol(k.name)), '|%s|' % L(x - c)
    if sp.degree(P, k) > 1:                                        # x^(k^2): the root by the power P itself
        rho = lim(sp.exp(sp.limit(sp.expand_log(sp.log(g), force=True) / P.subs(k, t), t, oo)), t)
        how = 'Root test, by the power of $%s$: $|a_{%%s}|^{1/(%s)} \\to %%s$' % (L(x - c), L(P))
        m, grown, r_of = 1, size, lambda rho: sp.simplify(1 / rho)
    else:
        if any(q.is_Pow and q.base.has(t) and q.exp.has(t) for q in g.atoms(sp.Pow)) and not g.has(sp.factorial, sp.gamma, sp.binomial):
            rho = lim(sp.exp(sp.limit(sp.expand_log(sp.log(g), force=True) / t, t, oo)), t)
            how = 'Root test: $\\sqrt[%s]{|a_{%s}|} \\to %s$'
        else:
            rho = lim(quotient(g, t), t)
            how = 'Ratio test: $\\left|\\frac{a_{%s+1}}{a_{%s}}\\right| \\to %s$'
        grown = size + ('^{%s}' % L(m) if m != 1 else '')
        r_of = lambda rho: sp.simplify(rho**(-1 / m))
    say = (lambda v: how % (S, v)) if sp.degree(P, k) > 1 else (lambda v: how % (S, S, v))
    if rho == 0:
        return sp.Reals, [node(say('0') + ' for every $%s$, so the series converges absolutely everywhere, and the radius of convergence is $\\infty$' % L(x))], oo, c
    if rho == oo:
        return sp.FiniteSet(c), [node(say('\\infty') + ' for every $%s \\ne %s$, so the series diverges there. At $%s = %s$ only finitely many terms are not 0. The radius of convergence is 0' % (L(x), L(c), L(x), L(c)))], sp.Integer(0), c
    r = r_of(rho)
    steps = [node(say((L(rho) + '\\,' if rho != 1 else '') + grown) + '. This is smaller than 1 for $%s < %s$ and larger than 1 for $%s > %s$. So the radius of convergence is $R = %s$, and only the two ends are left' % (
        size, L(r), size, L(r), L(r)))]
    ends = []
    for e in (c - r, c + r):
        e = sp.simplify(e)
        if sp.degree(P, k) > 1:
            b = sp.simplify(sp.sympify(C) * (parity(P, k) if (e - c).is_negative else 1) * abs(e - c)**P)
        else:
            b = sp.simplify(sp.powsimp(sp.sympify(C) * (e - c)**P, force=False))
        v, w = decide(b, k)
        ends.append((e, v))
        steps.append(node('At $%s = %s$ the series is $\\sum %s$. It %s' % (L(x), L(e), L(b), WORDS[v]), w))
    I = sp.Interval(ends[0][0], ends[1][0], ends[0][1] == DIV, ends[1][1] == DIV)
    return I, steps + [node('So it converges for $%s \\in %s$' % (L(x), brackets(I)))], r, c


# --- series in x that are not power series in x - c

def region(a, k, x):
    """(the set of x, steps, radius, centre) for any series in x: a power series in x - c as interval() does it; otherwise
    radius and centre are None, and the set is found, in this order,
        for a sum of terms: from each term, where both converge, when at every x one of them does;
        when |a_k| <= X(x) K(k) for all x, by |sin|, |cos| <= 1 or |sin u| <= |u|, and the sum of K converges: all x;
        for 1/k^s(x), alternating or not: as a p-series;
        for a power series C(k) u^P(k) in u = u(x), 1/x, 1/(x - 2), e^(-x): its u, and then x; with cos(k g(x)) beside it,
        inside the radius by |cos| <= 1, outside as the terms do not tend to 0, at the ends one by one."""
    try:
        return interval(a, k, x)
    except Open:
        pass
    try:
        a = sp.sympify(a)
        for way in (summed, bounded, pseries, substituted):
            got = way(a, k, x)
            if got is not None:
                I, steps = got
                return I, steps, None, None
        raise Open
    except (NotImplementedError, ValueError, TypeError, ZeroDivisionError, AttributeError, sp.PolynomialError, RecursionError) as e:
        raise Open from e


def domain(e, x):
    from sympy.calculus.util import continuous_domain
    return continuous_domain(e, x, sp.Reals)


def where(cond, x, D):
    from sympy.solvers.inequalities import solve_univariate_inequality
    return solve_univariate_inequality(cond, x, relational=False, domain=D)


def summed(a, k, x):
    if not a.is_Add:
        return None
    parts = [q for q in a.args]
    found = [region(q, k, x) for q in parts]
    D = domain(a.subs(k, sp.Integer(1)), x)
    if sp.Complement(D, sp.Union(*[f[0] for f in found])) != sp.EmptySet:
        raise Open                                       # where all parts diverge their sum may converge
    I = sp.Intersection(D, *[f[0] for f in found])
    return I, [node('The term $%s$ alone: its series converges for $%s \\in %s$' % (L(q), L(x), brackets(f[0])), f[1]) for q, f in zip(parts, found)] + [
        node('Where both converge, so does their sum. At every other $%s$ one converges and the other diverges, so the sum diverges. So the series converges for $%s \\in %s$' % (L(x), L(x), brackets(I)))]


def bounded(a, k, x):
    """|a_k| <= X(x) K(k) at every x: by 1 for sin and cos, by |u| for sin u when u tends to 0."""
    W = [q for q in a.atoms(sp.sin, sp.cos) if q.has(x) and q.has(k)]
    if not W:
        return None
    factors = [q.base if q.is_Pow and q.exp.is_positive else q for q in sp.Mul.make_args(a)]
    if any(q not in factors for q in W):                 # 1 - sin(k x): a bound for the sine is no bound for the term
        return None
    for small in (False, True):
        B, said = sp.Abs(a), []
        for q in W:
            u = q.args[0]
            if small and isinstance(q, sp.sin) and lim(smooth(u, k)[0].subs(x, 1), sp.Symbol(k.name, positive=True)) == 0:
                B, how = B.subs(q, sp.Abs(u)), '|%s| \\le %s' % (L(q), L(sp.Abs(u)))
            else:
                B, how = B.subs(q, 1), '|%s| \\le 1' % L(q)
            said.append(how)
        B = sp.powsimp(sp.expand_power_base(sp.Abs(B.subs(k, sp.Symbol(k.name, integer=True, positive=True))).subs(sp.Symbol(k.name, integer=True, positive=True), k), force=True), force=True)
        X, K = sp.Integer(1), sp.Integer(1)
        for q in sp.Mul.make_args(B):
            if q.has(x) and q.has(k):
                break
            X, K = (X * q, K) if q.has(x) else (X, K * q)
        else:
            X = sp.Abs(X.replace(lambda q: isinstance(q, sp.Abs), lambda q: q.args[0]))
            try:
                v, steps = decide(K, k)
            except Open:
                continue
            if v != ABS:
                continue
            D = domain(a.subs(k, sp.Integer(1)), x)
            return D, [node('For every $%s$: $%s$, so $|a_{%s}| \\le %s$' % (L(x), ', '.join(said), L(sp.Symbol(k.name)), L(X * K))),
                       node('$\\sum %s$ converges' % L(K), steps), node('So the series converges absolutely for every $%s$' % L(x))]
    return None


def pseries(a, k, x):
    """(-1)^k/k^s(x), or 1/k^s(x)"""
    flip, g = signs(a, k)
    c, rest = g.as_independent(x, k, as_Add=False)
    if not c.is_number or c == 0 or not rest.is_Pow:
        return None
    b, e = rest.as_base_exp()
    if b != k or e.has(k) or not e.has(x):
        return None
    p, S = -e, L(sp.Symbol(k.name))
    D = domain(p, x)
    A = where(p > 1, x, D)
    if not flip:
        return A, [node('For each $%s$ this is a $p$-series, $\\sum \\frac{1}{%s^{p}}$ with $p = %s$. It converges when $p > 1$ and diverges when $p \\le 1$. So the series converges for $%s \\in %s$' % (
            L(x), S, L(p), L(x), brackets(A)))]
    I = where(p > 0, x, D)
    return I, [node('For each $%s$ the sizes form a $p$-series, $\\sum \\frac{1}{%s^{p}}$ with $p = %s$, which converges when $p > 1$: then the series converges absolutely' % (L(x), S, L(p))),
               node('When $0 < p \\le 1$ the sizes $%s^{-p}$ decrease to 0, so the alternating series converges (Leibniz test), but not absolutely' % S),
               node('When $p \\le 0$ the sizes do not tend to 0, so the series diverges'),
               node('So the series converges for $%s \\in %s$, absolutely for $%s \\in %s$' % (L(x), brackets(I), L(x), brackets(A)))]


def substituted(a, k, x):
    """a = cos(k g(x)) C(k) u(x)^P(k), the cosine maybe left out: (C, u, P, the cosine or None), or None"""
    a = sp.powsimp(sp.expand_power_base(sp.expand_power_exp(a), force=True), force=True)
    C, W, pairs = sp.Integer(1), None, []
    for q in sp.Mul.make_args(a):
        if not q.has(x):
            C *= q
            continue
        if isinstance(q, sp.cos) and W is None and (q.args[0] / k).is_number is False and not (q.args[0] / k).has(k):
            W = q
            continue
        if isinstance(q, sp.exp) or q.is_Pow and q.base == sp.E:
            e = q.exp if q.is_Pow else q.args[0]
            if not e.is_polynomial(k):
                return None
            lead = sp.Poly(e, k).LC()
            P = sp.expand(e / lead)
            if P.has(x):
                return None
            pairs.append((sp.exp(lead), P))
            continue
        b, e = q.as_base_exp()
        if b.has(k) or e.has(x) or not e.has(k) or not e.is_polynomial(k):
            return None
        pairs.append((b, sp.expand(e)))
    if not pairs:
        return None
    lead = sp.Poly(pairs[0][1], k).LC()
    P = sp.expand(pairs[0][1] / lead)
    if sp.Poly(P, k).LC() < 0:
        P, lead = -P, -lead
    u = sp.Integer(1)
    for b, e in pairs:
        r = sp.simplify(e / P)
        if not r.is_number:
            return None
        u *= b**r
    u = sp.powsimp(u, force=True)
    P = exponent(P, k)
    y = sp.Dummy('y', real=True)
    I, steps, r, _ = around(C, sp.Integer(0), P, k, y)
    S = L(sp.Symbol(k.name))
    D = domain(u, x)
    if W is None:
        J = back(I, u, x, D)
        return J, [node('Put $y = %s$. Then the series is $\\sum %s$, a power series in $y$:' % (L(u), L(C * y**P)), steps),
                   node('And $y \\in %s$ exactly when $%s \\in %s$' % (brackets(I), L(x), brackets(J)))]
    if r == 0 or r == oo:
        return None
    J = back(sp.Interval.open(-r, r), u, x, D)
    edge = sp.Union(sp.solveset(sp.Eq(u, r), x, D), sp.solveset(sp.Eq(u, -r), x, D))
    if not isinstance(edge, sp.FiniteSet):
        return None
    at = []
    for z in edge.args:
        v, w = decide(a.subs(x, z), k)
        at.append(node('At $%s = %s$ the series is $\\sum %s$. It %s' % (L(x), L(z), L(sp.simplify(a.subs(x, z))), WORDS[v]), w))
        if v != DIV:
            J = sp.Union(J, sp.FiniteSet(z))
    return J, [node('Put $y = %s$. Leave out $%s$ for a moment: $\\sum %s$ is a power series in $y$:' % (L(u), L(W), L(C * y**P)), steps[:1]),
               node('When $|y| < %s$, that is for $%s \\in %s$: $|%s| \\le 1$, so the series converges absolutely' % (L(r), L(x), brackets(back(sp.Interval.open(-r, r), u, x, D)), L(W))),
               node('When $|y| > %s$ the terms $%s$ grow without bound, and $%s$ does not tend to 0 (if it is small, the next cosine is not), so the terms do not tend to 0, and the series diverges' % (L(r), L(C * y**P), L(W)))] + at + [
               node('So the series converges for $%s \\in %s$' % (L(x), brackets(J)))]


def back(I, u, x, D):
    """The x in D with u(x) in the set I."""
    if I == sp.Reals:
        return D
    if I == sp.EmptySet:
        return sp.EmptySet
    if isinstance(I, sp.FiniteSet):
        return sp.Union(*[sp.solveset(sp.Eq(u, c), x, D) for c in I.args])
    J = D
    if I.start != -oo:
        J = sp.Intersection(J, where(u > I.start if I.left_open else u >= I.start, x, D))
    if I.end != oo:
        J = sp.Intersection(J, where(u < I.end if I.right_open else u <= I.end, x, D))
    return J


def brackets(I, tex=True):
    w = (lambda e: L(e)) if tex else (lambda e: str(e).replace('**', '^'))
    if isinstance(I, sp.Union):                        # an interval with a point left out
        return (' \\cup ' if tex else ' U ').join(brackets(J, tex) for J in I.args)
    if isinstance(I, sp.FiniteSet):
        return ('\\{%s\\}' if tex else '{%s}') % w(I.args[0])
    if I == sp.Reals:
        I = sp.Interval(-oo, oo)
    if I == sp.EmptySet:
        return '\\emptyset' if tex else 'no x'
    if isinstance(I, sp.Complement) and isinstance(I.args[1], sp.FiniteSet):
        return brackets(I.args[0], tex) + (' \\setminus ' if tex else ' without ') + brackets(I.args[1], tex)
    return '%s%s, %s%s' % (('(' if I.left_open else '['), w(I.start), w(I.end), (')' if I.right_open else ']'))


# --- by numbers alone

def bell(width=250, times=8):
    """Smooth weights with the sum 1: a wave sin(w k) averaged with them is nearly 0 unless w is close to 0."""
    w = [1]
    for _ in range(times):
        run, out = 0, []
        for i in range(len(w) + width - 1):
            run += (w[i] if i < len(w) else 0) - (w[i - width] if i >= width else 0)
            out.append(run)
        w = out
    return [mp.mpf(v) / width**times for v in w]


BELL = bell()

def measure(a, k, at=None):
    """'absolutely', 'conditionally' or 'diverges' from the sizes of the terms far out, or None when the numbers do not tell."""
    try:
        with mp.workdps(260):
            F, at = build(a), dict(at or {})
            f = lambda n: mp.re(F({**at, k: mp.mpf(n)}))

            def top(u, n=24):
                """ln of the largest of neighbouring terms near e^u"""
                N = int(mp.floor(mp.exp(u)))
                y = max(abs(f(N + i)) for i in range(n))
                return mp.log(y) if y else -mp.inf
            U = (20, 40, 80, 160)
            T = [top(u) for u in U]
            if all(t == -mp.inf for t in T):
                return ABS
            if any(not mp.isfinite(t) for t in T[:2]):
                return ABS if T[-1] == -mp.inf else None
            if T[-1] > T[0] - mp.mpf('.2'):
                return DIV                               # the terms do not tend to 0
            p = [-(T[i + 1] - T[i]) / (U[i + 1] - U[i]) for i in range(3)]
            if min(p) > mp.mpf('1.2'):
                return ABS
            whole = False                                # the sum of the sizes is infinite?
            if max(p) < mp.mpf('.97'):
                whole = True
            else:                                        # like 1/k: the power of ln k tells, when it is steady
                g = [t + u for t, u in zip(T, U)]
                q = [-(g[i + 1] - g[i]) / mp.log(2) for i in range(3)]
                if abs(q[2] - q[1]) > mp.mpf('.012') and not min(q) > mp.mpf('1.7') and not max(q) < mp.mpf('.8') and not min(p) > mp.mpf('1.02'):
                    return None
                if min(p) > mp.mpf('1.02') or min(q) > mp.mpf('1.08'):
                    return ABS
                if max(q[1:]) > mp.mpf('1.02'):
                    return None
                whole = True
            N = 10**9 + 7                                # do neighbouring terms cancel?
            run, most, size = mp.mpf(0), [], max(abs(f(N + i)) for i in range(24))
            for i in range(1600):
                run += f(N + i)
                if i + 1 in (200, 400, 800, 1600):
                    most.append(abs(run) / size)
                best = max(best, abs(run) / size) if i else abs(run) / size
            if best < 60 and whole:
                # what is left when the waves are averaged out: (-1)^k/(sqrt k + (-1)^k) hides -1/k, and diverges
                left = []
                for u in (20, 40):
                    N = int(mp.floor(mp.exp(u)))
                    y = [f(N + i) for i in range(len(BELL))]
                    left.append((abs(mp.fdot(BELL, y)), max(map(abs, y))))
                if all(m < mp.mpf('1e-12') * s for m, s in left):
                    return COND
                if not all(m for m, _ in left):
                    return None
                fall = mp.log(left[0][0] / left[1][0]) / 20
                return COND if fall > mp.mpf('1.2') else DIV if fall < mp.mpf('1.02') else None
            return DIV if most[3] > 1.7 * most[2] > 2.8 * most[1] and most[3] > 200 else None
    except (ValueError, TypeError, ZeroDivisionError, OverflowError, ArithmeticError, MemoryError):
        return None
