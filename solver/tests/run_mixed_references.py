"""The reference answers of tests/outside-mixed.txt, each compared with a calculation that does not use the solver: mpmath
quadrature, sums and limits, SymPy only to read the expressions and take derivatives. Letters take the values in AT.

    run_mixed_references.py           prints one line per problem and the number that agree
"""
import re
import sys
from pathlib import Path

import mpmath as mp
import sympy as sp

HERE = Path(__file__).resolve().parent
x, y, z, t, s, k = sp.symbols('x y z t s k', real=True)
a, b, n = sp.symbols('a b n', positive=True)
AT = {a: sp.Rational(17, 10), b: sp.Rational(3, 5), n: 7}
NAMES = dict(x=x, y=y, z=z, t=t, s=s, k=k, a=a, b=b, n=n, abs=sp.Abs, log=sp.log, Heaviside=sp.Heaviside, Catalan=sp.Catalan, pi=sp.pi, oo=sp.oo)
mp.mp.dps = 30


def ex(text):
    return sp.sympify(text.replace('^', '**'), locals=NAMES)


def parts(body):
    m = re.fullmatch(r'(\w+)\((.*)\)', body.strip())
    out, depth, cur = [], 0, ''
    for c in m[2]:
        depth += c in '([' and 1 or (c in ')]' and -1 or 0)
        if c == ',' and depth == 0:
            out.append(cur.strip())
            cur = ''
        else:
            cur += c
    return m[1], out + [cur.strip()]


def fn(e, *v):
    return sp.lambdify(v, e.subs(AT), 'mpmath')


def num(e):
    return mp.mpmathify(sp.N(e.subs(AT), 30))


def close(u, w, tol=1e-12):
    return abs(u - w) <= tol * max(1, abs(w))


def ode(body, ref):
    """The reference put into the equation (residual 0 at several x) and into each condition."""
    _, args = parts(body)
    eq = args[0].replace("y'''", '(D3)').replace("y''", '(D2)').replace("y'", '(D1)')
    eq = re.sub(r'\by\b', '(D0)', eq)
    lhs, rhs = eq.split('=')
    D = [sp.diff(ref, x, j) for j in range(4)]
    res = (ex(lhs) - ex(rhs)).subs({sp.Symbol('D%d' % j): D[j] for j in range(4)})
    ok = all(abs(num(res.subs(x, q))) < 1e-20 for q in (sp.Rational(2, 5), sp.Rational(9, 10), sp.Rational(13, 10)))
    for c in args[2:]:
        m = re.fullmatch(r"y('*)\(([^)]*)\)=(.*)", c.replace(' ', ''))
        ok = ok and close(num(D[len(m[1])].subs(x, ex(m[2]))), num(ex(m[3])))
    return ok


def halve(f, lo, hi):
    """A root between lo and hi, where f changes sign, by bisection."""
    flo = mp.re(f(lo))
    for _ in range(120):
        m = (lo + hi) / 2
        fm = mp.re(f(m))
        if flo * fm <= 0:
            hi = m
        else:
            lo, flo = m, fm
    return (lo + hi) / 2


def roots(body, ref):
    """Each reference root solves the equation, and a scan of [-20, 20] finds no other real root."""
    _, args = parts(body)
    lhs, rhs = args[0].split('=')
    g = ex(lhs) - ex(rhs)
    want = [num(r) for r in ref]
    if not all(abs(num(g.subs(x, r))) < 1e-20 for r in ref):
        return False
    f = fn(g, x)
    found, prev = [], None
    for i in range(-4000, 4001):
        q = mp.mpf(i) / 200
        try:
            v = f(q)
            v = v.real if abs(v.imag) < 1e-25 else None if isinstance(v, mp.mpc) else v
        except (ValueError, ZeroDivisionError):
            v = None
        if v is not None and prev is not None and prev[1] * v <= 0:
            found.append(halve(f, prev[0], q) if prev[1] * v < 0 else (prev[0] if prev[1] == 0 else q))
        prev = (q, v) if v is not None else None
    found = [r for i, r in enumerate(found) if not any(abs(r - w) < 1e-9 for w in found[:i])]
    return len(found) == len(want) and all(any(abs(r - w) < 1e-9 for r in found) for w in want)


def region(vs, conds, f, ref):
    """The two kinds of region in the set: a disc of radius a, and the cylinder x^2 + y^2 < 1, 0 < z < 2."""
    if conds == ['x^2+y^2<a^2']:
        g = fn(f.subs({x: sp.Symbol('r') * sp.cos(sp.Symbol('q')), y: sp.Symbol('r') * sp.sin(sp.Symbol('q'))}) * sp.Symbol('r'), sp.Symbol('r'), sp.Symbol('q'))
        return mp.quad(g, [0, num(a)], [0, 2 * mp.pi])
    if conds == ['x^2+y^2<1', '0<z', 'z<2']:
        g = fn(f.subs({x: sp.Symbol('r') * sp.cos(sp.Symbol('q')), y: sp.Symbol('r') * sp.sin(sp.Symbol('q'))}) * sp.Symbol('r'), sp.Symbol('r'), sp.Symbol('q'), z)
        return mp.quad(g, [0, 1], [0, 2 * mp.pi], [0, 2])
    raise ValueError('a region this script does not know')


def check(body, ref_text):
    kind, args = parts(body.split(' for ')[0])
    if kind == 'solve':
        return roots(body, [ex(q) for q in ref_text.strip('{}').split(',')])
    ref = ex(ref_text)
    if kind == 'dsolve':
        return ode(body, ref)
    if kind == 'int' and args[1].startswith('['):
        return close(region(args[1], [c.replace(' ', '') for c in args[2:]], ex(args[0]), ref), num(ref))
    if kind == 'int' and args[0].startswith('int('):
        _, inner = parts(args[0])
        f, y0, y1, x0, x1 = ex(inner[0]), ex(inner[2]), ex(inner[3]), ex(args[2]), ex(args[3])
        g = fn(f, x, y)
        return close(mp.quad(lambda u: mp.quad(lambda w: g(u, w), [fn(y0, x)(u), fn(y1, x)(u)]), [num(x0), num(x1)]), num(ref))
    if kind == 'int' and len(args) == 4:
        lo, hi = ex(args[2]), ex(args[3])
        return close(mp.quad(fn(ex(args[0]), x), [num(lo) if lo.is_finite else -mp.inf if lo == -sp.oo else mp.inf, num(hi) if hi.is_finite else mp.inf]), num(ref))
    if kind == 'int':                                            # antiderivative: its derivative is the integrand
        d = sp.diff(ref, x) - ex(args[0])
        return all(abs(num(d.subs(x, q))) < 1e-20 for q in (sp.Rational(2, 5), sp.Rational(11, 10), sp.Rational(-3, 10)))
    if kind == 'sum':
        f, lo, hi = ex(args[0]), ex(args[2]), ex(args[3])
        at = {x: sp.Rational(2, 5)}
        g = fn(f.subs(at), k)
        total = mp.nsum(g, [num(lo), mp.inf]) if hi == sp.oo else mp.fsum(g(j) for j in range(int(num(lo)), int(num(hi)) + 1))
        return close(total, num(ref.subs(at)))
    if kind == 'limit':
        to = ex(args[2])
        g = fn(ex(args[0]), x)
        return close(mp.limit(g, mp.inf if to == sp.oo else num(to)), num(ref), 1e-9)
    if kind == 'diff':
        order = int(args[2]) if len(args) > 2 else 1
        return all(close(mp.diff(fn(ex(args[0]), x), q, order), num(ref.subs(x, q))) for q in (sp.Rational(2, 5), sp.Rational(13, 10)))
    if kind == 'taylor':
        c = mp.taylor(fn(ex(args[0]), x), num(ex(args[2])), int(args[3]))
        P = sp.Poly(ref, x)
        return all(close(c[j], num(P.coeff_monomial(x**j)), 1e-15) for j in range(int(args[3]) + 1))
    if kind == 'laplace':
        g = fn(ex(args[0]), t)
        return all(close(mp.quad(lambda u: g(u) * mp.exp(-q * u), [0, 5, 20, 60, mp.inf]), num(ref.subs(s, q))) for q in (sp.Rational(9, 10), sp.Rational(23, 10)))
    if kind == 'ilaplace':                                     # the Laplace transform of the reference gives the problem back
        h = fn(ref, t)
        return all(close(mp.quad(lambda u: h(u) * mp.exp(-q * u), [0, 2, 5, 20, 60, mp.inf]), num(ex(args[0]).subs(s, q))) for q in (sp.Rational(9, 10), sp.Rational(23, 10)))
    if kind == 'fourier':
        g = fn(ex(args[0]), x)
        q = num(sp.Rational(4, 5))
        got = mp.quad(lambda u: g(u) * mp.exp(1j * q * u), [-mp.inf, 0, mp.inf]) / mp.sqrt(2 * mp.pi)
        return close(got, num(ref.subs(k, sp.Rational(4, 5))))
    if kind == 'div':
        F = [ex(q) for q in args[0].strip('[]').split(',')]
        return sp.simplify(sum(sp.diff(c, v) for c, v in zip(F, (x, y, z))) - ref) == 0
    if kind == 'laplacian':
        f = ex(args[0])
        return sp.simplify(sum(sp.diff(f, v, 2) for v in (x, y, z)) - ref) == 0
    if kind == 'lineint':
        P, Q = (ex(q) for q in args[0].strip('[]').split(','))
        X, Y = (ex(q) for q in args[1].strip('[]').split(','))
        w = (P * sp.diff(X, t) + Q * sp.diff(Y, t)).subs({x: X, y: Y})
        return close(mp.quad(fn(w, t), [num(ex(args[3])), num(ex(args[4]))]), num(ref))
    if kind == 'flux':                                         # through the sphere of radius a, outwards, as a surface integral
        F = [ex(q) for q in args[0].strip('[]').split(',')]
        u, v = sp.symbols('u v')
        P = {x: a * sp.sin(u) * sp.cos(v), y: a * sp.sin(u) * sp.sin(v), z: a * sp.cos(u)}
        w = sum(c.subs(P) * P[q] / a for c, q in zip(F, (x, y, z))) * a**2 * sp.sin(u)
        return close(mp.quad(fn(w, u, v), [0, mp.pi], [0, 2 * mp.pi]), num(ref))
    if kind == 'circulation':                                  # around the circle of radius a, anticlockwise
        P, Q = (ex(q) for q in args[0].strip('[]').split(','))
        X, Y = a * sp.cos(t), a * sp.sin(t)
        w = (P * sp.diff(X, t) + Q * sp.diff(Y, t)).subs({x: X, y: Y})
        return close(mp.quad(fn(w, t), [0, 2 * mp.pi]), num(ref))
    raise ValueError('a kind this script does not know: ' + kind)


def main():
    good = total = 0
    for line in (HERE / 'outside-mixed.txt').read_text(encoding='utf-8').splitlines():
        if not line or line[0] == '#':
            continue
        half, rest = line.split(None, 1)
        body, ref = rest.split(' => ')
        try:
            ok = check(body.strip(), ref.strip())
        except Exception as e:
            ok = '%s: %s' % (type(e).__name__, e)
        total += 1
        good += ok is True
        print('%-5s %-6s %s' % (half, 'agrees' if ok is True else 'NO', body), '' if ok in (True, False) else ok)
    print('%d of %d reference answers agree' % (good, total))
    sys.exit(good != total)


if __name__ == '__main__':
    main()
