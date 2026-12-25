"""Equations such as cos(1/x) = 0 or sin(x^2) = 1/2: every unknown sits inside one expression u = g(x).

The equation is solved for u with gr/trig.py, which gives u = A + B n for every whole number n. Then g is undone. Only those n
count for which u is a value that g takes; the symbol n says which by what SymPy knows about it: any whole number, not 0, from 0
or from 1.
"""
import mpmath as mp
import sympy as sp

from . import trig
from .trig import NotThisKind

U = sp.Symbol('u', real=True)


def counters(n):
    """{kind: symbol}, all printed with the same letter."""
    return dict(all=n, nonzero=sp.Symbol(n.name, integer=True, nonzero=True), nonneg=sp.Symbol(n.name, integer=True, nonnegative=True), pos=sp.Symbol(n.name, integer=True, positive=True))


def kind_of(n):
    return 'pos' if n.is_positive else 'nonneg' if n.is_nonnegative else 'nonzero' if n.is_nonzero else 'all'


RANGE = {'all': r'0, \pm 1, \pm 2, \dots', 'nonzero': r'\pm 1, \pm 2, \pm 3, \dots', 'nonneg': r'0, 1, 2, \dots', 'pos': r'1, 2, 3, \dots'}


def fits(n, k):
    return {'all': True, 'nonzero': k != 0, 'nonneg': k >= 0, 'pos': k >= 1}[kind_of(n)]


def undo(g, x):
    """(values that g takes, [x as expressions of U]), for g without a constant added or in front."""
    b, e = g.as_base_exp()
    if isinstance(g, sp.log) and _line(g.args[0], x):
        return 'all', [_back(g.args[0], x, sp.exp(U))]
    if isinstance(g, sp.Abs) and _line(g.args[0], x):
        return 'nonneg', [_back(g.args[0], x, U), _back(g.args[0], x, -U)]
    if e.has(x) and not b.has(x) and b.is_positive and _line(e, x) and (b - 1).is_zero is False:
        return 'pos', [_back(e, x, sp.log(U) / sp.log(b))]
    if e.is_Rational and e != 1 and _line(b, x):
        p, q = e.p, e.q
        if q != 1 or p % 2:
            if p % 2 == 0 and q != 1:
                raise NotThisKind('this power')
            r = U**sp.Rational(q, p) if q != 1 or abs(p) == 1 else sp.sign(U) * sp.Abs(U)**sp.Rational(q, p)
            return ('nonzero' if p < 0 else 'all') if q == 1 else ('pos' if p < 0 else 'nonneg'), [_back(b, x, r)]
        return 'pos' if p < 0 else 'nonneg', [_back(b, x, s * U**sp.Rational(1, p)) for s in (1, -1)]
    raise NotThisKind('the expression inside')


def _line(e, x):
    return e.has(x) and e.is_polynomial(x) and sp.degree(e, x) == 1


def _back(e, x, v):
    """x from e = v, e of first degree."""
    a, b = e.coeff(x, 1) if e.is_Add or e.is_Mul else sp.diff(e, x), e.subs(x, 0)
    return (v - b) / a


def core(a, x):
    """(c, g, d) with a = c g + d; x^2 + 2 x + 5 = (x + 1)^2 + 4."""
    a = sp.expand(a) if a.is_polynomial(x) else a
    if a.is_polynomial(x) and sp.degree(a, x) == 2:
        p, q, r = sp.Poly(a, x).all_coeffs()
        return p, (x + q / (2 * p))**2, sp.simplify(r - q**2 / (4 * p))
    d, rest = a.as_independent(x, as_Add=True)
    c, g = rest.as_independent(x, as_Add=False)
    if g.is_Pow and g.base.is_Mul:                                  # (2 x)^(-1)
        k, h = g.base.as_independent(x, as_Add=False)
        if k.is_positive:
            c, g = c * k**g.exp, h**g.exp
    return c, g, d


def solve(f, x, n):
    """dict(g, values, undone, families = [(A, B, symbol)], solutions, inner = the equation in U)."""
    args = list(dict.fromkeys(q.args[0] for q in f.atoms(*trig.TRIG) if q.has(x)))
    if not args:
        raise NotThisKind('no trigonometric function')
    parts = {a: core(a, x) for a in args}
    g = parts[args[0]][1]
    if g == x or any(sp.simplify(h - g) != 0 for _, h, _ in parts.values()):
        raise NotThisKind('arguments')
    h = f.subs({a: c * U + d for a, (c, _, d) in parts.items()})
    if h.has(x):
        raise NotThisKind('the unknown appears outside as well')
    values, back = undo(g, x)
    N = counters(n)
    fam = []
    for s in trig.solve(h, U, n)['solutions']:
        B = sp.simplify(sp.diff(s, n))
        A = s.subs(n, 0)
        r = sp.N(A / B, 30)
        if not r.is_real:
            raise NotThisKind('letters')
        if B.is_positive is not True:
            if not (-B).is_positive:
                raise NotThisKind('letters')
            B, r = -B, -r
        r = mp.mpf(str(r))
        k = int(mp.floor(r + mp.mpf('1e-20')))                      # A into [0, B)
        A, zero = sp.simplify(A - k * B), abs(r - k) < mp.mpf('1e-20')
        if zero:
            A = sp.Integer(0)
        if values == 'all':
            fam.append((A, B, N['all']))
        elif values == 'nonzero':
            fam.append((A, B, N['nonzero' if zero else 'all']))
        else:
            fam.append((A, B, N['pos' if zero and values == 'pos' else 'nonneg']))
    sols = []
    for A, B, m in fam:
        for b in back:
            z = sp.expand(A + B * m)
            s = b.subs(U, z)
            s = sp.sqrt(sp.Rational(1) * z) * (1 if b.coeff(sp.sqrt(U)) > 0 else -1) if b in (sp.sqrt(U), -sp.sqrt(U)) else s
            if s not in sols:
                sols.append(s)
    return dict(g=g, values=values, back=back, inner=h, families=fam, solutions=sols)


# --- products: the unknown outside as well, as in sin(x)/x = 0

def without(sols, places, known):
    """Solutions a + n b that avoid the given numbers, one at most in each line: there n is counted from it and is not 0."""
    from .roots import counter
    out = []
    for s in sols:
        n = counter(s, known)
        hit = []
        for z in places:
            if n is None:
                hit += [z] if abs(complex(sp.N(s - z, 25))) < 1e-18 else []
                continue
            b = sp.diff(s, n)
            if b.has(n):
                raise NotThisKind('excluded points')
            k = sp.N((z - s.subs(n, 0)) / b, 25)
            if abs(sp.im(k)) < 1e-18 and abs(k - sp.Integer(round(float(sp.re(k))))) < 1e-18 and fits(n, round(float(sp.re(k)))):
                hit.append(z)
        hit = list(dict.fromkeys(hit))
        if not hit:
            out.append(s)
        elif n is not None:
            if len(hit) > 1 or kind_of(n) != 'all':
                raise NotThisKind('excluded points')
            out.append(hit[0] + sp.diff(s, n) * counters(n)['nonzero'])
    return out


def holes(f, gone, x):
    """Numbers at which the equation has no value because a divisor is zero, for polynomial divisors."""
    out = []
    for q in [sp.denom(sp.together(f))] + list(gone):
        if q.has(x):
            if not q.is_polynomial(x):
                continue
            out += [z for z in sp.roots(sp.Poly(q, x)) if z.is_real is not False]
    return list(dict.fromkeys(out))
