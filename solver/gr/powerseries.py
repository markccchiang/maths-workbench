"""The whole Taylor series of f about a: its general term, and the x for which it equals f.

    powerseries(exp(-x^2), x, 0)       sum of (-1)^n x^(2n)/n!, for every x
    powerseries(log(x), x, 1)          sum of (-1)^(n-1) (x - 1)^n/n, for 0 < x <= 2

The series is built from a few known ones (e^u, sin u, cos u, sinh u, cosh u, ln(1 + u), (1 + u)^p) by rules, each a step:
sums and constant factors, a polynomial factor, u = c x^m put in, partial fractions, products and powers of sines and cosines
written as sums, powers of sinh and cosh by e^x, a logarithm of a product as a sum of logarithms, and for atan, asin and the
like the series of f' integrated from a. The x come from the general term, by the tests for convergence (gr/convergence.py,
region); at an end where the series converges it equals f when f is continuous there (Abel's theorem).

A series is a polynomial head and lanes (c, m, j, lo): the sum over n >= lo of c(n) u^(m n + j), with u = x - a."""
import sympy as sp

from .convergence import Open, brackets, region
from .worked import L, node

oo = sp.oo


class Cannot(Exception):
    """No rule gives the series."""


class Series:
    def __init__(self, head, lanes, u, n):
        self.head, self.lanes, self.u, self.n = sp.expand(head), list(lanes), u, n

    def scaled(self, k):
        return Series(self.head * k, [(c * k, m, j, lo) for c, m, j, lo in self.lanes], self.u, self.n)

    def shifted(self, s):
        """times u^s"""
        return Series(self.head * self.u**s, [(c, m, j + s, lo) for c, m, j, lo in self.lanes], self.u, self.n)

    def plus(self, other):
        return Series(self.head + other.head, self.lanes + other.lanes, self.u, self.n)

    def put(self, d, k):
        """u -> d u^k"""
        u, n = self.u, self.n
        return Series(self.head.subs(u, d * u**k), [(c * d**(m * n + j), m * k, j * k, lo) for c, m, j, lo in self.lanes], u, n)

    def times(self, P):
        """times the polynomial P(u)"""
        out = Series(0, [], self.u, self.n)
        for (e,), c in sp.Poly(P, self.u).terms():
            out = out.plus(self.shifted(e).scaled(c))
        return out

    def integrated(self):
        """from 0 to u, term by term"""
        u, n = self.u, self.n
        for c, m, j, lo in self.lanes:
            if (-1 - j) % m == 0 and (-1 - j) // m >= lo:
                raise Cannot('a term 1/u')
        H = sp.expand(self.head)
        if any(q.as_coeff_exponent(u)[1] < 0 for q in sp.Add.make_args(H)):
            raise Cannot('a negative power')
        return Series(sp.integrate(H, (u, 0, u)), [(c / (m * n + j + 1), m, j + 1, lo) for c, m, j, lo in self.lanes], u, n)

    def lowest(self):
        """the lowest power of u, to see that no negative power is left"""
        P = [m * lo + j for c, m, j, lo in self.lanes] + [q.as_coeff_exponent(self.u)[1] for q in sp.Add.make_args(sp.expand(self.head)) if q != 0]
        return min(P) if P else 0


def known(name, u, n):
    """The series of a function of u about 0, and the words for it."""
    S = lambda c, m, j, lo=0: Series(0, [(c, m, j, lo)], u, n)
    if name == 'exp':
        return S(1 / sp.factorial(n), 1, 0), 'e^{t} = \\sum_{n=0}^{\\infty} \\frac{t^{n}}{n!}'
    if name == 'sin':
        return S((-1)**n / sp.factorial(2 * n + 1), 2, 1), '\\sin t = \\sum_{n=0}^{\\infty} \\frac{(-1)^{n} t^{2n+1}}{(2n+1)!}'
    if name == 'cos':
        return S((-1)**n / sp.factorial(2 * n), 2, 0), '\\cos t = \\sum_{n=0}^{\\infty} \\frac{(-1)^{n} t^{2n}}{(2n)!}'
    if name == 'sinh':
        return S(1 / sp.factorial(2 * n + 1), 2, 1), '\\sinh t = \\sum_{n=0}^{\\infty} \\frac{t^{2n+1}}{(2n+1)!}'
    if name == 'cosh':
        return S(1 / sp.factorial(2 * n), 2, 0), '\\cosh t = \\sum_{n=0}^{\\infty} \\frac{t^{2n}}{(2n)!}'
    if name == 'log':
        return S((-1)**(n - 1) / n, 1, 0, 1), '\\ln(1 + t) = \\sum_{n=1}^{\\infty} \\frac{(-1)^{n-1} t^{n}}{n}, \\quad -1 < t \\le 1'
    raise Cannot(name)


def binomial(p, u, n):
    """(1 + u)^p"""
    if p.is_Integer and p >= 0:
        return Series(sp.expand((1 + u)**p), [], u, n), '(1 + t)^{%s} = %s' % (L(p), L(sp.expand((1 + sp.Symbol('t'))**p)))
    if p == -1:
        return Series(0, [((-1)**n, 1, 0, 0)], u, n), '\\frac{1}{1 + t} = \\sum_{n=0}^{\\infty} (-1)^{n} t^{n}, \\quad |t| < 1'
    if p.is_Integer:                                     # (1 + u)^(-q) = sum of (-1)^n C(n + q - 1, q - 1) u^n
        q = -p
        c = sp.expand_func(sp.binomial(n + q - 1, q - 1))
        return Series(0, [((-1)**n * sp.factor(c), 1, 0, 0)], u, n), '(1 + t)^{%s} = \\sum_{n=0}^{\\infty} (-1)^{n} \\binom{n + %s}{%s} t^{n}, \\quad |t| < 1' % (L(p), q - 1, q - 1)
    # C(p, n) = p (p - 1) ... (p - n + 1)/n!: the first q factors are positive, the rest negative, so with the sign written out
    # C(p, n) = K (-1)^(n - q) (q - p)(q - p + 1) ... /n! = K (-1)^(n - q) rf(q - p, n - q)/n! for n >= q
    q = max(0, int(sp.ceiling(p)))
    K = sp.rf(p - q + 1, q)
    head = sum(sp.binomial(p, i) * u**i for i in range(q))
    c = K * (-1)**(n - q) * sp.rf(q - p, n - q) / sp.factorial(n)
    return Series(head, [(c, 1, 0, q)], u, n), '(1 + t)^{%s} = \\sum_{n=0}^{\\infty} \\binom{%s}{n} t^{n}, \\quad |t| < 1, \\text{ where } \\binom{%s}{n} = %s \\text{ for } n \\ge %s' % (
        L(p), L(p), L(p), L(c), q)


def monomial(e, u):
    """e = c0 + c1 u^m: (c0, c1, m), or None"""
    e = sp.expand(e)
    if not e.is_polynomial(u):
        return None
    P = sp.Poly(e, u)
    T = [(k, c) for (k,), c in P.terms() if k > 0]
    if len(T) != 1:
        return None
    return P.coeff_monomial(1), T[0][1], T[0][0]


class Builder:
    def __init__(self, u, n):
        self.u, self.n, self.said, self.depth, self.fractional = u, n, [], 0, False

    def say(self, t, s=()):
        self.said.append(node(t, s))

    def of(self, g):
        u, n = self.u, self.n
        g = sp.sympify(g)
        if not g.has(u):
            return Series(g, [], u, n)
        if g.is_polynomial(u):
            return Series(sp.expand(g), [], u, n)
        if g.is_rational_function(u):
            return self.rational(g)
        if g.is_Add:
            out = Series(0, [], u, n)
            for q in g.args:
                out = out.plus(self.of(q))
            return out
        if g.is_Mul:
            c, rest = g.as_independent(u, as_Add=False)
            if c != 1:
                return self.of(rest).scaled(c)
            F = sp.Mul.make_args(rest)
            poly = [q for q in F if q.is_polynomial(u)]
            down = [q for q in F if q.is_Pow and q.base == u and q.exp.is_Rational and (q.exp < 0 if q.exp.is_Integer else self.fractional)]
            others = [q for q in F if q not in poly and q not in down]
            if len(others) == 1 and (poly or down):
                S = self.of(others[0])
                if poly:
                    P = sp.expand(sp.Mul(*poly))
                    S = S.times(P)
                    self.say('Multiply by $%s$' % L(P))
                if down:
                    s = sum(q.exp for q in down)
                    S = S.shifted(s)
                    if S.lowest() < 0 and not (self.fractional and S.lowest() > -1):   # u^(-1/2): integrable, for an integral up to u
                        raise Cannot('a negative power')
                    self.say('Divide by $%s$' % L(u**(-s)) if s < 0 else 'Multiply by $%s$' % L(u**s))
                return S
            return self.rewritten(g)
        if g.is_Pow:
            b, e = g.as_base_exp()
            if e.has(u):
                if b.has(u):
                    raise Cannot('u^u')
                return self.of(sp.exp(e * sp.log(b)))
            if e.is_Integer and e > 0:
                return self.rewritten(g)
            return self.power(b, e)
        if isinstance(g, sp.exp):
            w = monomial(g.args[0], u)
            if w is None:
                raise Cannot('exp')
            c0, c1, m = w
            S, words = known('exp', u, n)
            self.say('$%s$%s%s' % (words, '' if c1 * u**m == sp.Symbol('t') else ', with $t = %s$' % L(c1 * u**m), '' if c0 == 0 else ', times $e^{%s}$' % L(c0)))
            return S.put(c1, m).scaled(sp.exp(c0))
        if isinstance(g, (sp.sin, sp.cos, sp.sinh, sp.cosh)):
            w = monomial(g.args[0], u)
            if w is None:
                raise Cannot('trig')
            c0, c1, m = w
            if c0 != 0:
                v = sp.Dummy('v')
                h = sp.expand_trig(g.func(c0 + v)) if isinstance(g, (sp.sin, sp.cos)) else sp.expand(g.func(c0 + v).expand(trig=True))
                h = h.subs(v, c1 * u**m)
                self.say('$%s = %s$' % (L(g), L(h)))
                return self.of(h)
            S, words = known(g.func.__name__, u, n)
            self.say('$%s$, with $t = %s$' % (words, L(c1 * u**m)))
            return S.put(c1, m)
        if isinstance(g, sp.log):
            return self.logarithm(g)
        if isinstance(g, sp.Integral):
            h, (t, lo, hi) = g.function, g.limits[0]
            if lo != 0 or hi != u:
                raise Cannot('integral')
            S = self.of(h.subs(t, u))
            self.say('Integrate term by term, from 0 to $%s$' % L(u))
            return S.integrated()
        return self.by_derivative(g)

    def power(self, b, e):
        """(c0 + c1 u^m)^e by the binomial series"""
        u, n = self.u, self.n
        w = monomial(b, u)
        if w is None or w[0] == 0 or not (w[0].is_positive or e.is_Integer):
            raise Cannot('power')
        c0, c1, m = w
        S, words = binomial(e, u, n)
        v = c1 / c0 * u**m
        self.say('$%s = %s\\left(%s\\right)^{%s}$, and $%s$, with $t = %s$' % (L(b**e), '' if c0**e == 1 else L(c0**e) + '\\,', L(1 + v), L(e), words, L(v)))
        return S.put(c1 / c0, m).scaled(c0**e)

    def rewritten(self, g):
        """products and powers of sines and cosines as sums, of sinh and cosh by e^u, and powers expanded"""
        from sympy.simplify.fu import TR8
        u = self.u
        if g.has(sp.sinh, sp.cosh):
            h = sp.expand(sp.powsimp(sp.expand(g.rewrite(sp.exp))))
        elif g.has(sp.sin, sp.cos):
            h = sp.expand(TR8(g))
        else:
            h = sp.expand(g)
        h = sp.powsimp(h)
        if h == g or not h.is_Add:
            raise Cannot('product')
        self.say('Write it as a sum: $%s = %s$' % (L(g), L(h)))
        return self.of(h)

    def rational(self, g):
        u, n = self.u, self.n
        g = sp.factor(sp.cancel(g))
        h = sp.apart(g, u)
        if h != g and h.is_Add:
            self.say('Partial fractions: $%s = %s$' % (L(g), L(h)))
            out = Series(0, [], u, n)
            for q in sp.Add.make_args(h):
                out = out.plus(self.fraction(q))
            return out
        return self.fraction(h)

    def fraction(self, q):
        """c u^s / (b0 + b1 u^m)^p"""
        u, n = self.u, self.n
        if q.is_polynomial(u):
            return Series(sp.expand(q), [], u, n)
        num, den = sp.fraction(sp.cancel(q))
        c, D = sp.factor(den).as_independent(u, as_Add=False)
        b, p = D.as_base_exp()
        if not p.is_Integer or monomial(b, u) is None:
            raise Cannot('fraction')
        S = self.power(b, -p)
        if not num.is_polynomial(u):
            raise Cannot('fraction')
        return S.times(sp.expand(num / c))

    def logarithm(self, g):
        u, n = self.u, self.n
        arg = sp.factor(g.args[0])
        if not arg.is_rational_function(u):
            return self.by_derivative(g)
        k, F = sp.factor_list(sp.numer(arg), u)
        k2, G = sp.factor_list(sp.denom(arg), u)
        parts = [(f, e) for f, e in F] + [(f, -e) for f, e in G]
        C = k / k2
        terms = []
        for f, e in parts:
            c0 = f.subs(u, 0)
            if c0 == 0:
                raise Cannot('log u')
            C *= c0**e
            terms.append((sp.expand(f / c0), e))
        if not C.is_positive:
            raise Cannot('log of a negative number')
        S = Series(sp.log(C), [], u, n)
        if len(terms) > 1 or C != 1:
            pieces = ([L(sp.log(C))] if C != 1 else []) + ['%s\\ln\\left(%s\\right)' % ('' if e == 1 else '-' if e == -1 else L(e) + '\\,', L(f)) for f, e in terms]
            self.say('$%s = %s$' % (L(g), ' + '.join(pieces).replace('+ -', '- ')))
        for f, e in terms:
            w = monomial(f, u)
            if w is None:
                S = S.plus(self.by_derivative(sp.log(f)).scaled(e))
                continue
            _, c1, m = w
            L1, words = known('log', u, n)
            self.say('$%s$, with $t = %s$' % (words, L(c1 * u**m)))
            S = S.plus(L1.put(c1, m).scaled(e))
        return S

    def by_derivative(self, g):
        """g(0) + the integral from 0 of the series of g'"""
        u = self.u
        if self.depth > 1:
            raise Cannot('too deep')
        d = sp.simplify(sp.diff(g, u))
        if d.has(*[type(q) for q in g.atoms(sp.Function)]) and not isinstance(g, sp.log):
            raise Cannot('the derivative is no simpler')
        g0 = sp.simplify(g.subs(u, 0))
        if not g0.is_finite:
            raise Cannot('no value at the centre')
        self.say('Its derivative is $%s$' % L(d))
        self.depth += 1
        try:
            S = self.of(d)
        finally:
            self.depth -= 1
        self.say('Integrate term by term from the centre%s' % ('' if g0 == 0 else ', and add the value $%s$ there' % L(g0)))
        return S.integrated().plus(Series(g0, [], u, self.n))


def prepared(f, x):
    """a^x as e^(x ln a), and nothing else changed"""
    return f.replace(lambda q: q.is_Pow and not q.base.has(x) and q.exp.has(x) and q.base != sp.E, lambda q: sp.exp(q.exp * sp.log(q.base)))


def tidy(c, n):
    try:
        from .clock import TimeUp, limit
        with limit(4):
            t = sp.simplify(sp.combsimp(sp.powsimp(c, force=True)))
        return t if sp.count_ops(t) <= sp.count_ops(c) else c
    except Exception:
        return c


def fits(c, n, i):
    """c(i) is a number as written: no factorial or gamma of a negative whole number, no division by 0"""
    for q in c.atoms(sp.factorial, sp.gamma, sp.factorial2, sp.binomial, sp.Pow, sp.RisingFactorial):
        if isinstance(q, sp.RisingFactorial):
            z = q.args[1].subs(n, i)
            if z.is_integer and z < 0:
                return False
            continue
        if isinstance(q, sp.Pow):
            if q.exp.is_negative and q.base.subs(n, i) == 0:
                return False
            continue
        z = q.args[0].subs(n, i)
        if z.is_integer and (z < 0 if not isinstance(q, sp.gamma) else z <= 0):
            return False
    return c.subs(n, i).is_finite is not False


def merged(S):
    """Lanes with the same steps of power joined, each started as low as it can, and the head kept short."""
    u, n = S.u, S.n
    groups, head = {}, sp.expand(S.head)
    for c, m, j, lo in S.lanes:
        r = j % m
        s = (j - r) // m
        groups.setdefault((m, r), []).append((c.subs(n, n - s), lo + s))
    lanes = []
    for (m, r), L_ in sorted(groups.items()):
        lo = max(q[1] for q in L_)
        c = 0
        for ci, li in L_:
            for i in range(li, lo):
                head += ci.subs(n, i) * u**(m * i + r)
            c += ci
        c = tidy(c, n)
        if c == 0:
            continue
        head = sp.expand(head)
        at = lambda i: (sp.Poly(head, u).coeff_monomial(u**(m * i + r)) if head.is_polynomial(u) else 0) if r.is_integer else head.coeff(u**(m * i + r))
        for _ in range(4):                                       # the head and the first terms of the lane together
            if at(lo) == 0 and c.subs(n, lo) != 0:
                break
            head, lo = sp.expand(head + c.subs(n, lo) * u**(m * lo + r)), lo + 1
        while lo > 0 and m * (lo - 1) + r >= 0 and fits(c, n, lo - 1):   # and back, while the head has the lane's own terms
            v = c.subs(n, lo - 1)
            if sp.simplify(at(lo - 1) - v) != 0:
                break
            head, lo = sp.expand(head - v * u**(m * (lo - 1) + r)), lo - 1
        lanes += halves(c, m, r, lo, n)
    return Series(head, lanes, u, n)


def halves(c, m, r, lo, n):
    """A lane whose every other coefficient is 0, as one lane of the others: (1 - (-1)^n)/n is 2/(2n + 1) at the odd n."""
    try:
        v = [sp.simplify(c.subs(n, i)) for i in range(lo, lo + 8)]
    except (TypeError, ValueError):
        return [(c, m, r, lo)]
    for s in (0, 1):
        if all(z == 0 for z in v[s::2]) and any(z != 0 for z in v[1 - s::2]):
            t = (lo + 1 - s) % 2                              # the n left are t, t + 2, ...: n = 2 n' + t
            d = tidy(sp.simplify(c.subs(n, 2 * n + t)), n)
            start = (lo - t + 1) // 2
            return [(d, 2 * m, m * t + r, start)]
    return [(c, m, r, lo)]


def written(S, x, a):
    """the series as an expression in x"""
    u, n = S.u, S.n
    w = x - a
    out = S.head.subs(u, w)
    for c, m, j, lo in S.lanes:
        out += sp.Sum(c * w**(m * n + j), (n, lo, oo))
    return out


def expand(f, x, a, n):
    """(the series as an expression in x, the set of x, steps)"""
    S, built, B = series_of(f, x, a, n)
    series = written(S, x, a)
    parts = [(c.subs(n, n - (j - j % m) // m), m, j % m, lo + (j - j % m) // m) for c, m, j, lo in built.lanes]
    I, said = where(S, x, a, f, parts)
    if a != 0:
        B.say('Put back $u = %s$' % L(x - a))
    return series, I, B.said + [node('So $%s = %s$' % (L(f), L(series)))] + said


def series_of(f, x, a, n, fractional=False):
    """(the series joined into lanes, the series as built, the builder with its steps); with fractional, a factor
    u^(p/q) is allowed, as in the integral of u^(1/3) cos u (a series in powers u^(p/q + k))"""
    u = x if a == 0 else sp.Symbol('u', real=True)
    B = Builder(u, n)
    B.fractional = fractional
    try:
        g = prepared(f, x).subs(x, a + u)
        if a != 0:
            shown = sp.factor(sp.cancel(g)) if g.is_rational_function(u) else g
            B.say('Put $u = %s$: then $f = %s$' % (L(x - a), L(shown)))
        built = B.of(g)
        S = merged(built)
    except (NotImplementedError, ValueError, TypeError, ZeroDivisionError, AttributeError, sp.PolynomialError, RecursionError) as e:
        raise Cannot(str(e)) from e
    if S.lowest() < 0:
        raise Cannot('a negative power')
    return S, built, B


def where(S, x, a, f, parts=None):
    """The x where the series converges, kept only where it equals f. When the general term is too hard for the tests,
    the parts the series was built from are used: their sum converges where the part with the smallest radius does, when
    that radius is the smallest of all, since the others then converge absolutely there and a little beyond."""
    n, w = S.n, x - a
    if not S.lanes:
        return sp.Reals, [node('A polynomial: it equals $f$ for every $%s$' % L(x))]
    try:
        I, said = converging(S.lanes, n, w, x)
    except Cannot:
        if not parts:
            raise
        I, said = by_parts(parts, n, w, x)
    for e in ends(I):
        said.append(node(at_end(f, x, e, I)))
    said.append(node('So the series equals $f$ for $%s \\in %s$' % (L(x), brackets(I))))
    return I, said


def one(c, m, j, n, w, x):
    """(the set of x, steps, radius) for the sum of c(n) w^(m n + j)"""
    t = c * w**(m * n + j)
    if t.free_symbols - {n, x}:                               # letters: only when the ratio of coefficients tends to 0
        q = sp.simplify(sp.combsimp(c.subs(n, n + 1) / c))
        z = sp.limit(sp.Abs(q).subs(n, sp.Symbol(n.name, positive=True)), sp.Symbol(n.name, positive=True), oo) if q.has(n) else None
        if z != 0:
            raise Cannot('letters')
        return sp.Reals, [node('Ratio test: $\\left|\\frac{c_{n+1}}{c_{n}}\\right| = %s \\to 0$, so the series converges for every $%s$' % (L(sp.Abs(q)), L(x)))], oo
    try:
        I, steps, r, _ = region(t, n, x)
    except Open as e:
        raise Cannot('the interval') from e
    return I, steps, r


def converging(lanes, n, w, x):
    found = [(c * w**(m * n + j),) + one(c, m, j, n, w, x) for c, m, j, lo in lanes]
    if len(found) == 1:
        return found[0][1], [node('Where it converges:', found[0][2])]
    if all(q[1] == sp.Reals for q in found):
        return sp.Reals, [node('The part $\\sum %s$ converges for every $%s$' % (L(t), L(x)), s) for t, I, s, r in found]
    return smallest(found, x)


def smallest(found, x):
    R = [q[3] for q in found]
    if any(r is None for r in R):
        raise Cannot('no radius')
    least = min(R, key=lambda r: float(r))
    if sum(1 for r in R if r == least) != 1:
        raise Cannot('two parts with the same radius')
    t, I, s, r = next(q for q in found if q[3] == least)
    return I, [node('The part $\\sum %s$ has the radius %s:' % (L(q[0]), '$\\infty$' if q[3] == oo else '$%s$' % L(q[3])), q[2]) for q in found] + [
        node('The other parts have larger radii, so they converge absolutely wherever $|%s| \\le %s$. So the series converges just where $\\sum %s$ does: for $%s \\in %s$' % (
            L(x - (I.start + I.end) / 2) if isinstance(I, sp.Interval) and I.start.is_finite else L(x), L(least), L(t), L(x), brackets(I)))]


def by_parts(parts, n, w, x):
    """the lanes the series was built from, before they were joined"""
    found = [(c * w**(m * n + j),) + one(c, m, j, n, w, x) for c, m, j, lo in parts]
    if all(q[1] == sp.Reals for q in found):
        return sp.Reals, [node('The series is built from parts that each converge for every $%s$' % L(x), [node('$\\sum %s$:' % L(t), s) for t, I, s, r in found])]
    return smallest(found, x)


def at_end(f, x, e, I):
    """At an end where the series converges, its sum is the limit of f from inside (Abel's theorem)."""
    side = '+' if I.contains(e + sp.Rational(1, 10**6)) else '-'
    words = 'At $%s = %s$ the series converges, so by Abel\'s theorem its sum there is the limit of $f$ from inside' % (L(x), L(e))
    if f.has(sp.Integral):
        try:
            v = sp.N(f.subs(x, e), 15)
        except (TypeError, ValueError):
            v = None
        if v is None or not v.is_finite or not v.is_number:
            raise Cannot('the integral at the end')
        return words + ', the integral up to $%s$, which converges' % L(e)
    try:
        lim = sp.limit(f, x, e, side)
        v = f.subs(x, e)
    except (NotImplementedError, ValueError, TypeError) as z:
        raise Cannot('the end') from z
    if not lim.is_finite:
        raise Cannot('f is not finite at an end where the series converges')
    if v.is_finite and sp.simplify(v - lim) == 0:
        return words + ', which is $f(%s) = %s$' % (L(e), L(v))
    if v.is_finite:
        raise Cannot('f jumps at the end')
    return words + ', $%s$; $f$ has no value there as written, and the series gives its limit' % L(lim)


def ends(I):
    """the finite ends that belong to I"""
    parts = I.args if isinstance(I, sp.Union) else [I]
    out = []
    for J in parts:
        if isinstance(J, sp.Interval):
            out += [e for e, o in ((J.start, J.left_open), (J.end, J.right_open)) if e.is_finite and not o]
    return out
