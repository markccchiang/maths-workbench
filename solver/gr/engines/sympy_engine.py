"""Ask SymPy."""
import sympy as sp

from ..fns import to_sympy
from ..problem import Answer

NAME = 'sympy'


def pieces(r):
    """Answers from a result that may hold conditions."""
    if r.has(sp.Integral, sp.Sum, sp.nan, sp.zoo):
        if not isinstance(r, sp.Piecewise):
            return
    if isinstance(r, sp.Piecewise):
        for e, c in r.args:
            if not e.has(sp.Integral, sp.Sum, sp.nan, sp.zoo):
                yield Answer(e, NAME, [] if c == sp.true else list(c.args) if isinstance(c, sp.And) else [c])
    else:
        yield Answer(r, NAME)


def run(p, seconds=25, probe=None):
    from .everyday import TASKS, sympy_run
    if p.type in TASKS:
        yield from sympy_run(p, seconds)
        return
    if p.type == 'ode':
        from .ode import sympy_run as ode_run
        yield from ode_run(p, seconds)
        return
    if p.type == 'odes':
        from .odes import sympy_run as odes_run
        yield from odes_run(p, seconds)
        return
    if p.type == 'matrix':
        from .matrix import sympy_run as matrix_run
        yield from matrix_run(p, seconds)
        return
    if p.type == 'value':                                 # the exact value, as SymPy works it out
        e = p.data['e']
        yield Answer(e, NAME)
        for h in (sp.simplify, sp.nsimplify, sp.radsimp, lambda u: sp.simplify(sp.expand_complex(u)) if u.has(sp.I) else u):
            try:
                r = h(e)
                if r != e and not r.has(sp.Float):
                    yield Answer(r, NAME)
            except Exception:
                pass
        return
    if p.type == 'inequality':
        from .signs import sympy_run as signs_run
        try:
            yield from signs_run(p)
        except Exception:
            pass
        return
    d = p.data
    x, f = d['x'], to_sympy(d['f']) if 'f' in d else None
    if p.type == 'sum':
        for h in (lambda: sp.summation(f, (x, d['a'], d['b'])), lambda: sp.Sum(sp.expand_func(f), (x, d['a'], d['b'])).doit()):
            try:
                r = h()
            except Exception:
                continue
            yield from pieces(r)
        return
    if p.type == 'ilaplace':
        s, t = d['s'], d['t']
        try:
            r = sp.inverse_laplace_transform(to_sympy(d['F']), s, t)
            r = r.subs(sp.Heaviside(t), 1).replace(sp.Heaviside, lambda *a: sp.Heaviside(*a))
            if not r.has(sp.InverseLaplaceTransform):
                yield from pieces(r)
        except Exception:
            pass
        return
    if p.type == 'transform':
        f0, s, kind = to_sympy(d['f0']), d['s'], d['kind']
        k = sp.Symbol('k_', real=True)
        native = {'laplace': lambda: sp.laplace_transform(f0, x, s, noconds=True),
                  'mellin': lambda: sp.mellin_transform(f0, x, s, noconds=True),
                  'fouriersin': lambda: sp.sine_transform(f0, x, s),
                  'fouriercos': lambda: sp.cosine_transform(f0, x, s),
                  # SymPy: ∫ f e^{-2πikx} dx; here: (2π)^{-1/2} ∫ f e^{iξx} dx, so k = -ξ/(2π)
                  'fourier': lambda: sp.fourier_transform(f0, x, k).subs(k, -s / (2 * sp.pi)) / sp.sqrt(2 * sp.pi)}[kind]
        if kind in ('fourier', 'fouriersin', 'fouriercos') and s.is_positive:
            from ..joined import by_integral                 # a transform in pieces along k, joined into one answer; first, as
            # the native routines give one piece only, or (for sin 2x / x) a wrong one
            try:
                r = by_integral(f0, x, s, kind)
                if r is not None:
                    yield Answer(r, NAME)
            except Exception:
                pass
        try:
            r = native()
            if not r.has(sp.LaplaceTransform, sp.MellinTransform, sp.FourierTransform, sp.SineTransform, sp.CosineTransform):
                yield from pieces(r)
        except Exception:
            pass
    if p.type == 'indefinite':
        for kw in ({}, {'manual': True}, {'risch': False, 'heurisch': True}):
            try:
                r = sp.integrate(f, x, **kw)
            except Exception:
                continue
            if r.has(x):
                yield from pieces(r)
        return
    a, b = d['a'], d['b']
    for kw in ({}, {'meijerg': True}, {'heurisch': True}):
        try:
            r = sp.integrate(f, (x, a, b), conds='none' if kw else 'piecewise', **kw)
        except Exception:
            continue
        yield from pieces(r)
