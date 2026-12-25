"""Gradient, divergence, curl and Laplacian in polar, cylindrical and spherical coordinates:  curl([0, r, 0], cylindrical)

Order of the coordinates, whatever their names:
    polar        distance from the origin, angle
    cylindrical  distance from the z axis, angle round it, z
    spherical    distance from the origin, angle from the positive z axis, angle round it
Components are along the unit vectors of the coordinates at the point. The answer is made with the scale factors; the check does not use them:
`cartesian` turns the typed field into its Cartesian components, takes their derivatives in x, y, z, and turns the result back.
"""
import re

import mpmath as mp
import sympy as sp

USUAL = {'polar': 'r phi', 'cylindrical': 'r phi z', 'spherical': 'r theta phi'}
WORD = re.compile(r'\s*(?:in\s+)?(polar|cylindrical|spherical)(?:\s+coordinates)?\s*$', re.I)
OPS = ('grad', 'div', 'curl', 'laplacian')


def usual(kind):
    return list(sp.symbols(USUAL[kind]))


def scale(kind, xs):
    """Scale factors: the length of a small step in each coordinate, divided by the step."""
    one = sp.Integer(1)
    return {'polar': [one, xs[0]], 'cylindrical': [one, xs[0], one], 'spherical': [one, xs[0], xs[0] * sp.sin(xs[1])]}[kind]


def real(kind, xs):
    """Stand-ins with the right signs, so that roots are simplified."""
    return {x: sp.Dummy(x.name, positive=True) if i == 0 else sp.Dummy(x.name, real=True) for i, x in enumerate(xs)}


def value(op, f, xs, kind, short):
    h, D = scale(kind, xs), sp.diff
    J = sp.prod(h)
    if op == 'grad':
        return sp.Tuple(*[short(D(f, x) / k) for x, k in zip(xs, h)])
    if op == 'div':
        return short(sum(D(g * J / k, x) for g, x, k in zip(f, xs, h)) / J)
    if op == 'laplacian':
        return short(sum(D(D(f, x) * J / k**2, x) for x, k in zip(xs, h)) / J)
    G = [g * k for g, k in zip(f, h)]
    part = lambda i, j: short((D(G[j], xs[i]) - D(G[i], xs[j])) / (h[i] * h[j]))
    return part(0, 1) if len(xs) == 2 else sp.Tuple(part(1, 2), part(2, 0), part(0, 1))


# --- the check, by way of x, y, z

def place(rng):
    """Coordinates of a place away from the axis, where every coordinate is defined."""
    q = lambda a, b: sp.Rational(rng.randint(int(a * 97), int(b * 97)), 97)
    return q(.3, 2), q


def frame(kind, v):
    """(the point in x, y, z; the unit vectors there) for the values v of the coordinates."""
    c, s = mp.cos, mp.sin
    if kind == 'spherical':
        r, t, p = v
        return [r * s(t) * c(p), r * s(t) * s(p), r * c(t)], [[s(t) * c(p), s(t) * s(p), c(t)], [c(t) * c(p), c(t) * s(p), -s(t)], [-s(p), c(p), mp.mpf(0)]]
    r, p = v[:2]
    P, U = [r * c(p), r * s(p)], [[c(p), s(p)], [-s(p), c(p)]]
    return (P, U) if kind == 'polar' else (P + [v[2]], [u + [mp.mpf(0)] for u in U] + [[mp.mpf(0), mp.mpf(0), mp.mpf(1)]])


def back(kind, P, near):
    """The coordinates of a point close to the place `near`; smooth also for slightly complex points."""
    x, y = P[:2]
    s = mp.sqrt(x * x + y * y)
    phi = near[2 if kind == 'spherical' else 1]
    c0, s0 = mp.cos(phi), mp.sin(phi)
    phi = phi + mp.atan((y * c0 - x * s0) / (x * c0 + y * s0))
    if kind == 'spherical':
        return [mp.sqrt(x * x + y * y + P[2]**2), mp.pi / 2 - mp.atan(P[2] / s), phi]
    return [s, phi] + P[2:]


def wanted(op, F, xs, kind, at, way, partial_):
    """The answer at one place, from values of the typed functions only."""
    near = [mp.mpmathify(at[x]) for x in xs]
    P0, U = frame(kind, near)
    N = len(xs)
    Z = [sp.Dummy('xyz'[i]) for i in range(N)]
    here = dict(zip(Z, P0))

    def coords(q):
        return dict(zip(xs, back(kind, [q[z] for z in Z], near)))
    if op in ('grad', 'laplacian'):
        g = lambda q: F[0]({**at, **coords(q)})
        if op == 'laplacian':
            return [sum(partial_(g, here, z, 2, way) for z in Z)]
        G = [partial_(g, here, z, 1, way) for z in Z]
        return [sum(a * b for a, b in zip(u, G)) for u in U]

    def part(i):
        def g(q):
            v = coords(q)
            m = {**at, **v}
            u = frame(kind, [v[x] for x in xs])[1]
            return sum(f(m) * w[i] for f, w in zip(F, u))
        return g
    D = lambda i, j: partial_(part(i), here, Z[j], 1, way)
    if op == 'div':
        return [sum(D(i, i) for i in range(N))]
    if N == 2:
        return [D(1, 0) - D(0, 1)]
    C = [D(2, 1) - D(1, 2), D(0, 2) - D(2, 0), D(1, 0) - D(0, 1)]
    return [sum(a * b for a, b in zip(u, C)) for u in U]


# --- what the page shows

L = lambda e: sp.latex(e, ln_notation=True)


def told(kind, xs, vector):
    a = [L(x) for x in xs]
    what = {'polar': '$%s$ is the distance from the origin and $%s$ the angle', 'cylindrical': '$%s$ is the distance from the $z$ axis, $%s$ the angle round it and $%s$ the height',
            'spherical': '$%s$ is the distance from the origin, $%s$ the angle from the positive $z$ axis and $%s$ the angle round that axis. Many books swap the names of the two angles'}[kind] % tuple(a)
    names = ', '.join(r'$\mathbf{e}_{%s}$' % z for z in a)
    return 'In %s coordinates: %s.%s' % (kind, what, ' The components are along the unit vectors %s.' % names if vector else '')


def steps(op, f, xs, kind, v, node):
    h, D = scale(kind, xs), sp.diff
    J, a = sp.prod(h), [L(x) for x in xs]
    s = lambda e: L(sp.simplify(e))
    d = lambda e, x: r'\frac{\partial}{\partial %s}\left(%s\right)' % (L(x), L(e))
    over = lambda k, t: t if k == 1 else r'\frac{1}{%s}\, %s' % (L(k), t)
    out = [node('A step in one coordinate covers a length that depends on the place. The scale factors are $%s$' % r',\ '.join('h_{%s} = %s' % (n, L(k)) for n, k in zip(a, h)))]
    if op == 'grad':
        return out + [node('Divide each derivative by its scale factor', [node('$%s = %s$' % (over(k, d(f, x)), s(D(f, x) / k))) for x, k in zip(xs, h)])]
    if op == 'div':
        return out + [node(r'Multiply each component by the other scale factors, differentiate, add, and divide by $%s$' % L(J), [
            node('$%s = %s$' % (over(J, d(sp.simplify(g * J / k), x)), s(D(g * J / k, x) / J))) for g, x, k in zip(f, xs, h)]), node('Their sum is $%s$' % L(v))]
    if op == 'laplacian':
        return out + [node(r'The Laplacian is the divergence of the gradient: for each coordinate $q$ with scale factor $h$, differentiate $\frac{%s}{h^{2}}\, \frac{\partial f}{\partial q}$ and divide by $%s$' % (L(J), L(J)), [
            node('$%s = %s$' % (over(J, d(sp.simplify(D(f, x) * J / k**2), x)), s(D(D(f, x) * J / k**2, x) / J))) for x, k in zip(xs, h)]), node('Their sum is $%s$' % L(v))]
    G = [sp.simplify(g * k) for g, k in zip(f, h)]
    one = lambda i, j: node(r'$%s = %s$' % (over(h[i] * h[j], r'\left(%s - %s\right)' % (d(G[j], xs[i]), d(G[i], xs[j]))), s((D(G[j], xs[i]) - D(G[i], xs[j])) / (h[i] * h[j]))))
    return out + [node('Multiply each component by its own scale factor and take the differences of the derivatives', [one(0, 1)] if len(xs) == 2 else [one(1, 2), one(2, 0), one(0, 1)])]
