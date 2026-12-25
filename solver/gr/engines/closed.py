"""The solver's own methods: the Beta function and sums taken to N (gr/closed.py), tests for convergence (gr/convergence.py), Fourier series (gr/fourier.py),
Laplace transforms of periodic functions and inverses by the derivative (gr/laprules.py)."""
import sympy as sp

from ..clock import TimeUp, limit
from ..closed import NotThisKind, indefinite_value, integral_value, sum_value
from ..problem import Answer

NAME = 'closed'


def run(p, seconds=25, probe=None):
    if p.type in ('converges', 'fourierseries', 'powerseries', 'approx', 'series2', 'fouriervalue', 'diffs', 'domains', 'monotone'):
        from importlib import import_module
        try:
            with limit(seconds):
                value = import_module('..types.' + p.type, __package__).find(p)
        except TimeUp:
            return
        if isinstance(value, Answer):                     # with its conditions, such as n >= 4
            yield value
        elif value is not None:
            yield Answer(value, NAME)
        return
    if p.type in ('transform', 'ilaplace'):
        from ..fns import to_sympy
        from ..laprules import by_derivative, periodic
        d = p.data
        try:
            with limit(seconds):
                if p.type == 'ilaplace':
                    r = by_derivative(to_sympy(d['F']), d['s'], d['t'])
                elif d['kind'] == 'laplace':
                    r = periodic(to_sympy(d['f0']), d['x'], d['s'])
                else:
                    r = None
        except (TimeUp, sp.PolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError, AttributeError, KeyError, RecursionError):
            return
        if r is not None:
            yield Answer(r[1], NAME)
            return
        yield from by_routes(p, seconds)
        return
    h = {'integral': integral_value, 'sum': sum_value, 'indefinite': indefinite_value}.get(p.type)
    if not h:
        return
    try:
        with limit(seconds):
            r = h(p)
        yield Answer(r[1], NAME, list(r[2]) if len(r) > 2 else [])      # with the conditions it holds under, if any
        return
    except (NotThisKind, TimeUp, sp.PolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError, AttributeError, KeyError, RecursionError):
        pass
    if p.type == 'integral':
        yield from by_routes(p, seconds)


def by_routes(p, seconds):
    """The values the routes of the worked steps reach: residues, series term by term, symmetry and more."""
    from ..worked_definite import route_values
    try:
        with limit(seconds):
            for v, cs in route_values(p):
                yield Answer(v, NAME, cs)
    except (TimeUp, Exception):
        return
