"""Turn a SymPy expression into a fast mpmath function. Unknown parts raise CannotEvaluate."""
import mpmath as mp
import sympy as sp

from .fns import MP


class CannotEvaluate(Exception):
    pass


CONST = {sp.pi: lambda: +mp.pi, sp.E: lambda: +mp.e, sp.EulerGamma: lambda: +mp.euler, sp.Catalan: lambda: +mp.catalan,
         sp.GoldenRatio: lambda: +mp.phi, sp.I: lambda: mp.mpc(0, 1), sp.oo: lambda: mp.inf, -sp.oo: lambda: -mp.inf}


def build(e):
    """Return f(env) where env maps symbols to numbers."""
    if e in CONST:
        c = CONST[e]
        return lambda v: c()
    if e.is_Integer:
        n = int(e)
        return lambda v: mp.mpf(n)
    if e.is_Rational:
        p, q = int(e.p), int(e.q)
        return lambda v: mp.mpf(p) / q
    if e.is_Float:
        s = str(e)
        return lambda v: mp.mpf(s)
    if e.is_Symbol:
        def sym(v):
            try:
                return v[e]
            except KeyError:
                raise CannotEvaluate('no value for %s' % e)
        return sym
    if e is sp.S.ComplexInfinity or e is sp.nan:
        raise CannotEvaluate('undefined value')
    if e.is_Add:
        F = [build(a) for a in e.args]
        return lambda v: mp.fsum(f(v) for f in F)
    if e.is_Mul:
        F = [build(a) for a in e.args]

        def mul(v):
            r = mp.mpf(1)
            for f in F:
                r = r * f(v)
            return r
        return mul
    if e.is_Pow:
        if e.exp == sp.Rational(1, 2):
            b = build(e.base)
            return lambda v: mp.sqrt(b(v))
        if e.exp.is_Integer:
            b, n = build(e.base), int(e.exp)
            return lambda v: b(v)**n
        b, p = build(e.base), build(e.exp)
        return lambda v: mp.power(b(v), p(v))
    if isinstance(e, sp.Piecewise):
        P = [(build(x), cond(c)) for x, c in e.args]

        def piece(v):
            for x, c in P:
                if c(v):
                    return x(v)
            return mp.nan
        return piece
    if isinstance(e, (sp.Sum, sp.Product)):
        if len(e.limits) != 1:
            raise CannotEvaluate('nested sum')
        k, a, b = e.limits[0]
        f, A, B, prod = build(e.function), build(a), build(b), isinstance(e, sp.Product)

        def total(v):
            lo, hi = A(v), B(v)
            g = lambda n: f({**v, k: mp.mpf(n)})
            if hi == mp.inf:
                return (mp.nprod if prod else mp.nsum)(g, [int(lo), mp.inf])
            lo, hi = int(mp.ceil(lo)), int(mp.floor(hi))
            if hi - lo > 5000:
                raise CannotEvaluate('very long sum')
            return (mp.fprod if prod else mp.fsum)(g(n) for n in range(lo, hi + 1))
        return total
    if isinstance(e, sp.hyper):
        A, B, Z = [build(a) for a in e.ap], [build(b) for b in e.bq], build(e.argument)
        return lambda v: mp.hyper([a(v) for a in A], [b(v) for b in B], Z(v))
    if isinstance(e, sp.meijerg):
        G = [[[build(a) for a in p] for p in s] for s in ((e.an, e.aother), (e.bm, e.bother))]
        Z = build(e.argument)
        return lambda v: mp.meijerg(*[[[f(v) for f in p] for p in s] for s in G], Z(v))
    if e.is_Function:
        n, F = type(e).__name__, [build(a) for a in e.args]
        rule = MP.get(n)
        if rule is None:
            raise CannotEvaluate('function %s' % n)
        return lambda v: rule(*[f(v) for f in F])
    raise CannotEvaluate(type(e).__name__)


def cond(c):
    """A condition as a True/False function of the values."""
    if c in (sp.true, True):
        return lambda v: True
    if c in (sp.false, False):
        return lambda v: False
    if isinstance(c, sp.And):
        P = [cond(a) for a in c.args]
        return lambda v: all(p(v) for p in P)
    if isinstance(c, sp.Or):
        P = [cond(a) for a in c.args]
        return lambda v: any(p(v) for p in P)
    if isinstance(c, sp.Not):
        p = cond(c.args[0])
        return lambda v: not p(v)
    if isinstance(c, sp.core.relational.Relational):
        a, b, op = build(c.lhs), build(c.rhs), c.rel_op

        def rel(v):
            x, y = a(v), b(v)
            if op in ('==', '!='):
                same = abs(x - y) <= mp.mpf(10)**(5 - mp.mp.dps) * max(1, abs(x))
                return same == (op == '==')
            x, y = mp.re(x), mp.re(y)
            return {'<': x < y, '<=': x <= y, '>': x > y, '>=': x >= y}[op]
        return rel
    raise CannotEvaluate('condition %s' % c)


def value(e, v=None):
    return mp.mpmathify(build(sp.sympify(e))(v or {}))


def fn(e, x, v=None):
    """One-variable function of x with the other values fixed."""
    f, v = build(e), dict(v or {})

    def g(t):
        v[x] = t
        return f(v)
    return g
