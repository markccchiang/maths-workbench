"""Tests for formulas of gradient, divergence, curl and Laplacian in other coordinates (the pages' `coordinates:` lines):

    coordinates: div(F) = d(r*F.r, r)/r + d(F.phi, phi)/r + d(F.z, z) in cylindrical

The right side is worked out for random fields with exact derivatives. The left side is the same field written with x, y and z and
differentiated there by difference quotients (gr/curvilinear.py), so no scale factor is used on that side.
"""
import ast
import random

import mpmath as mp
import sympy as sp

from .curvilinear import USUAL, usual, wanted
from .formulas import DIGITS, Wrong
from .types.vector import partial_

TEX = {'r': 'r', 'theta': r'\theta', 'phi': r'\phi', 'z': 'z'}
LEFT = {'grad(f)': ('grad', r'\nabla f'), 'div(F)': ('div', r'\nabla \cdot \mathbf{F}'), 'curl(F)': ('curl', r'\nabla \times \mathbf{F}'), 'laplacian(f)': ('laplacian', r'\nabla^2 f')}


def field(xs, rng):
    q = lambda: sp.Rational(rng.choice([-1, 1]) * rng.randint(3, 19), 10)
    return sum(q() * sp.sin(sum(q() * x for x in xs) + q()) for _ in range(2)) + q() * sp.prod(xs) + sum(q() * x**2 for x in xs)


def both(n, xs, at):
    """(expression, LaTeX, how loosely it binds) of one side."""
    go = lambda m: both(m, xs, at)
    own = {x.name: x for x in xs}
    br = lambda p, least: p[1] if p[2] >= least else r'\left(%s\right)' % p[1]
    if isinstance(n, ast.Constant) and isinstance(n.value, int):
        return sp.Integer(n.value), str(n.value), 5
    if isinstance(n, ast.Name) and n.id in own:
        return own[n.id], TEX[n.id], 5
    if isinstance(n, ast.Name) and n.id == 'f':
        return at['f'], 'f', 5
    if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == 'F' and n.attr in own:
        return at['F'][xs.index(own[n.attr])], 'F_%s' % TEX[n.attr], 5
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
        a = go(n.operand)
        return -a[0], '-' + br(a, 2), 1
    if isinstance(n, ast.BinOp):
        a, b = go(n.left), go(n.right)
        if isinstance(n.op, ast.Add):
            return a[0] + b[0], a[1] + ' + ' + b[1], 1
        if isinstance(n.op, ast.Sub):
            return a[0] - b[0], a[1] + ' - ' + br(b, 2), 1
        if isinstance(n.op, ast.Mult):
            t = br(b, 4)
            return a[0] * b[0], br(a, 2) + ('' if t.startswith(r'\left(') else r'\,') + t, 2
        if isinstance(n.op, ast.Div):
            long = a[2] < 2 or r'\frac' in a[1]
            return a[0] / b[0], r'\frac{1}{%s}%s%s' % (b[1], '' if a[2] < 2 else r'\,', br(a, 2)) if long else r'\frac{%s}{%s}' % (a[1], b[1]), 2 if long else 4
        if isinstance(n.op, ast.Pow):
            s = r'\sin^{%s}%s' % (b[1], a[1][4:]) if a[1].startswith(r'\sin') else '%s^{%s}' % (br(a, 5), b[1])
            return a[0]**b[0], s, 4
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
        if n.func.id in ('sin', 'cos') and len(n.args) == 1:
            a = go(n.args[0])
            return getattr(sp, n.func.id)(a[0]), r'\%s %s' % (n.func.id, br(a, 5)), 4
        if n.func.id == 'd' and len(n.args) in (2, 3):
            a, b = go(n.args[0]), go(n.args[1])
            k = len(n.args) - 1
            if b[0] in xs and (k == 1 or go(n.args[2])[0] == b[0]):
                up, low = ('^{2}', r'\partial %s^{2}' % b[1]) if k == 2 else ('', r'\partial ' + b[1])
                return sp.diff(a[0], b[0], k), r'\frac{\partial%s %s}{%s}' % (up, a[1], low) if a[2] == 5 else r'\frac{\partial%s}{%s}\left(%s\right)' % (up, low, a[1]), 4
    raise Wrong('this cannot be used in a formula for coordinates: %s' % ast.unparse(n))


def test(text, fails=None, seed=1):
    body, _, kind = text.rpartition(' in ')
    left, _, right = body.partition('=')
    kind, left = kind.strip(), left.strip()
    if kind not in USUAL or left not in LEFT or fails:
        raise Wrong('expected  grad(f), div(F), curl(F) or laplacian(f) = ... in cylindrical, spherical or polar:  %s' % text)
    xs, (op, shown) = usual(kind), LEFT[left]
    n = ast.parse(right.strip().replace('^', '**'), mode='eval').body
    N = n.elts if isinstance(n, ast.List) else [n]
    for k in range(3):
        rng = random.Random('%s %d' % (seed, k))
        at = {'f': field(xs, rng), 'F': [field(xs, rng) for _ in xs]}
        R = [both(m, xs, at) for m in N]
        q = lambda a, b: sp.Rational(rng.randint(int(a * 97), int(b * 97)), 97)
        place = dict(zip(xs, [q(.4, 2)] + ([q(.4, 2.7), q(-3, 3)] if kind == 'spherical' else [q(-3, 3), q(-2, 2)])))
        with mp.workdps(DIGITS // 2):
            num = {x: mp.mpf(v.p) / v.q for x, v in place.items()}
            F = [(lambda m, g=sp.lambdify(xs, e, 'mpmath'): g(*[m[x] for x in xs])) for e in (at['F'] if op in ('div', 'curl') else [at['f']])]
            want = wanted(op, F, xs, kind, num, 'step', partial_)
            got = [sp.lambdify(xs, r[0], 'mpmath')(*[num[x] for x in xs]) for r in R]
            if len(got) != len(want) or any(abs(a - b) > mp.mpf(10)**-9 * (1 + abs(a)) for a, b in zip(want, got)):
                raise Wrong('the two sides are %s and %s:  %s' % ([mp.nstr(a, 8) for a in want], [mp.nstr(b, 8) for b in got], text))
    t = [r[1] for r in R]
    if len(t) > 1:                                             # written with the unit vectors
        out = ''
        for r, x in zip(R, xs):
            s = r[1] if r[2] >= 2 else r'\left(%s\right)' % r[1]
            out += (' + ' if out else '') + s + r'\,\mathbf{e}_{%s}' % TEX[x.name]
        t = [out]
    return '%s = %s' % (shown, t[0]), []
