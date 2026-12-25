"""Gradient, divergence, curl and the like, potentials (gr/types/vector.py), and largest and smallest values (gr/types/extrema.py)."""
import sympy as sp

from .. import curvilinear
from ..clock import TimeUp, limit
from ..problem import Answer


def short(e):
    """The shortest of a few forms."""
    out = [e]
    for f in (sp.factor, sp.simplify, lambda z: sp.factor(sp.simplify(z)), sp.expand):
        try:
            with limit(5):
                out.append(f(e))
        except (TimeUp, Exception):
            pass
    return min(out, key=lambda z: (z.count_ops(), len(str(z))))


def value(d):
    """With real variables, so that |x| and square roots have their usual derivatives."""
    R = curvilinear.real(d['coords'], d['xs']) if d.get('coords') else {x: sp.Dummy(x.name, real=True) for x in d['xs']}
    inn = lambda z: None if z is None else [e.xreplace(R) for e in z] if isinstance(z, list) else z.xreplace(R)
    v = _value({**d, 'f': inn(d['f']), 'xs': list(R.values()), 'dir': inn(d.get('dir')), 'at': inn(d.get('at'))})
    return v.xreplace({b: a for a, b in R.items()})


def _value(d):
    op, f, xs = d['op'], d['f'], d['xs']
    D = sp.diff
    if d.get('coords'):
        return curvilinear.value(op, f, xs, d['coords'], short)
    from .. import curves
    if op in curves.NOUN:
        return curves.value(d, short)
    if op == 'grad':
        G = [D(f, x) for x in xs]
        if d.get('at'):
            G = [g.subs(dict(zip(xs, d['at'])), simultaneous=True) for g in G]
        return sp.Tuple(*[short(g) for g in G])
    if op == 'div':
        return short(sum(D(g, x) for g, x in zip(f, xs)))
    if op == 'laplacian':
        return short(sum(D(f, x, 2) for x in xs))
    if op == 'curl':
        if len(xs) == 2:
            return short(D(f[1], xs[0]) - D(f[0], xs[1]))
        x, y, z = xs
        return sp.Tuple(short(D(f[2], y) - D(f[1], z)), short(D(f[0], z) - D(f[2], x)), short(D(f[1], x) - D(f[0], y)))
    if op == 'jacobian':
        return sp.ImmutableMatrix([[short(D(g, x)) for x in xs] for g in f])
    if op == 'hessian':
        return sp.ImmutableMatrix([[short(D(f, x, y)) for y in xs] for x in xs])
    if op == 'directional':
        n = sp.sqrt(sum(z**2 for z in d['dir']))
        e = sum(D(f, x) * u for x, u in zip(xs, d['dir'])) / n
        return short(e.subs(dict(zip(xs, d['at'])), simultaneous=True) if d['at'] else e)
    return potential(f, xs)[0]


def potential(F, xs):
    """(potential or EmptySet, the steps taken): integrate one component after the other."""
    pairs = [(i, j, short(sp.diff(F[j], xs[i]) - sp.diff(F[i], xs[j]))) for i in range(len(xs)) for j in range(i + 1, len(xs))]
    if any(c != 0 and not (c.is_zero or sp.simplify(c) == 0) for _, _, c in pairs):
        return sp.EmptySet, next((i, j, c) for i, j, c in pairs if c != 0)
    phi, log = sp.Integer(0), []
    for x, f in zip(xs, F):
        need = sp.simplify(f - sp.diff(phi, x))
        part = sp.integrate(sp.expand(need), x) if need != 0 else sp.Integer(0)
        if part.has(sp.Integral, sp.Piecewise, sp.I):
            part = sp.integrate(need, x)
        part = sp.expand(part.replace(lambda e: isinstance(e, sp.Piecewise), lambda e: e.args[0][0]))      # sin(x y)/y for y != 0; the check looks at the whole
        if part.has(sp.Integral):
            raise ValueError('no formula')
        log.append((x, f, phi, need, part))
        phi += part
    return short(phi), log


def run(p, seconds=25):
    if p.type == 'extrema':
        from ..extrema import answers
        yield from answers(p, seconds)
        return
    try:
        with limit(seconds):
            yield Answer(value(p.data), 'vector')
    except (TimeUp, ValueError, NotImplementedError):
        return
