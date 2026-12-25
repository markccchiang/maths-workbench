"""A second, independent calculation with Arb. It covers finite ranges and ranges whose ends fade
exponentially after a change of variable; anything else raises NotCovered."""
import flint
import mpmath as mp
import sympy as sp
from flint import acb, arb

from .fns import _from_arb, _to_arb


class NotCovered(Exception):
    pass


def build(e, x, v):
    """e as a function of (point, analytic flag) on balls of complex numbers."""
    if not e.has(x):
        from .numeric import value
        with mp.workdps(60):
            c = _to_arb(value(e, v))
        return lambda z, an: acb(c)
    if e == x:
        return lambda z, an: z
    if e.is_Add or e.is_Mul:
        F = [build(a, x, v) for a in e.args]
        if e.is_Add:
            return lambda z, an: sum((f(z, an) for f in F), acb(0))

        def mul(z, an):
            r = acb(1)
            for f in F:
                r = r * f(z, an)
            return r
        return mul
    if e.is_Pow or isinstance(e, sp.exp):
        b, p = e.as_base_exp()
        if b == sp.E:
            f = build(p, x, v)
            return lambda z, an: f(z, an).exp()
        f = build(b, x, v)
        if p.is_Integer:
            n = int(p)
            return lambda z, an: f(z, an)**n
        if p == sp.Rational(1, 2):
            return lambda z, an: f(z, an).sqrt(analytic=an)
        g = build(p, x, v)
        return lambda z, an: (f(z, an).log(analytic=an) * g(z, an)).exp()
    n = type(e).__name__
    if not e.is_Function:
        raise NotCovered(n)
    F = [build(a, x, v) for a in e.args]
    entire = {'sin': acb.sin, 'cos': acb.cos, 'sinh': acb.sinh, 'cosh': acb.cosh, 'tan': acb.tan, 'cot': acb.cot,
              'sec': acb.sec, 'csc': acb.csc, 'tanh': acb.tanh, 'coth': acb.coth, 'sech': acb.sech, 'csch': acb.csch,
              'gamma': acb.gamma, 'digamma': acb.digamma, 'erf': acb.erf, 'erfc': acb.erfc, 'erfi': acb.erfi}
    if n in entire:
        h = entire[n]
        return lambda z, an: h(F[0](z, an))
    if n == 'log':
        return lambda z, an: F[0](z, an).log(analytic=an)
    ic, one = acb(0, 1), acb(1)
    if n == 'atan':
        def atan(z, an):
            w = F[0](z, an) * ic
            return ((one + w).log(analytic=an) - (one - w).log(analytic=an)) / (2 * ic)
        return atan
    if n in ('asin', 'acos'):
        def asin(z, an):
            w = F[0](z, an)
            r = -ic * (ic * w + ((one - w) * (one + w)).sqrt(analytic=an)).log(analytic=an)
            return r if n == 'asin' else acb.pi() / 2 - r
        return asin
    if n == 'asinh':
        def asinh(z, an):
            w = F[0](z, an)
            return (w + (w * w + 1).sqrt(analytic=an)).log(analytic=an)
        return asinh
    if n in ('besselj', 'besseli') and not e.args[0].has(x):
        whole = e.args[0].is_Integer
        h = acb.bessel_j if n == 'besselj' else acb.bessel_i

        def bessel(z, an):
            w = F[1](z, an)
            if an and not whole and w.real.contains(0) and w.imag.contains(0):
                return acb('nan')
            if an and not whole and not w.real > 0:
                return acb('nan')
            return h(w, F[0](z, an))
        return bessel
    if n in ('besselk', 'bessely') and not e.args[0].has(x):
        h = acb.bessel_k if n == 'besselk' else acb.bessel_y

        def bessel2(z, an):
            w = F[1](z, an)
            return h(w, F[0](z, an)) if not an or w.real > 0 else acb('nan')
        return bessel2
    raise NotCovered(n)


def integrate(f, x, a, b, v, digits=15):
    """Value by Arb, as an mpmath number."""
    from .numeric import value
    old, flint.ctx.prec = flint.ctx.prec, 170
    try:
        with mp.workdps(60):
            A, B = value(a, v), value(b, v)
            if A == -mp.inf and B == mp.inf:
                x1 = integrate(f, x, sp.Integer(0), b, v, digits)
                return x1 + integrate(f.subs(x, -x), x, sp.Integer(0), b, v, digits)
            if A == -mp.inf:
                return integrate(f.subs(x, -x), x, -b, sp.oo, v, digits)
            F = build(f, x, v)
            if B == mp.inf:                                          # x = A + e^t
                p = _to_arb(A)
                g = lambda t, an: F(acb(p) + t.exp(), an) * t.exp()
            else:                                                    # x = A + (B-A)/(1+e^-t)
                p, w = _to_arb(A), _to_arb(B - A)
                g = lambda t, an: F(acb(p) + acb(w) / (1 + (-t).exp()), an) * acb(w) / (2 * (t / 2).cosh())**2
            size = lambda t: abs(_from_arb(g(acb(_to_arb(t)), False)))
            top = max(size(mp.mpf(t)) for t in (-2, -1, 0, 1, 2))
            ends = []
            for s in (-1, 1):
                t = mp.mpf(3)
                while True:
                    y = max(size(s * t), size(s * (t + .37)))
                    if not mp.isfinite(y):
                        raise NotCovered('the ends of the range')
                    if y < top * mp.mpf(10)**(-digits - 2):
                        break
                    t *= 1.25
                    if t > 110:
                        raise NotCovered('slow decay')
                ends.append(s * t)
            r = acb.integral(g, acb(_to_arb(ends[0])), acb(_to_arb(ends[1])), rel_tol=arb(2)**-60, abs_tol=arb(2)**-90,
                             eval_limit=200000)
            if not r.is_finite() or r.rel_accuracy_bits() < 36:
                raise NotCovered('not accurate enough')
            z = _from_arb(r)
            return z.real if isinstance(z, mp.mpc) and abs(z.imag) < 1e-20 * abs(z) else z
    except (ValueError, TypeError, ZeroDivisionError, OverflowError) as e:
        raise NotCovered(str(e))
    finally:
        flint.ctx.prec = old
