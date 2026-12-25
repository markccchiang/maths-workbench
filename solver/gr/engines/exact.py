"""Exact equations and integrating factors (see gr/exact.py): the solution y = ... when F(x, y) = C can be solved for y, else F(x, y) = C."""
import sympy as sp

from ..clock import TimeUp, limit
from ..exact import NotThisKind, clairaut, explicit, homogeneous, solve
from ..problem import Answer

NAME = 'exact'


def run(p, seconds=25, probe=None):
    if not p.data['ics']:
        try:
            with limit(8):
                yield Answer(clairaut(p.data), NAME)
        except (NotThisKind, TimeUp, Exception):
            pass
    try:
        with limit(seconds):
            eq, steps = solve(p.data)
            ys = explicit(eq, p.data['Y'][0])
    except (NotThisKind, TimeUp, sp.PolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError, AttributeError, KeyError):
        if not p.data['ics']:
            try:
                with limit(min(seconds, 15)):
                    e, _ = homogeneous(p.data)
                    ys = explicit(e, p.data['Y'][0])
                if ys:
                    yield Answer(sp.FiniteSet(*ys) if len(ys) > 1 else ys[0], NAME)
                yield Answer(e, NAME)
            except (NotThisKind, TimeUp, Exception):
                pass
        return
    if ys:
        yield Answer(sp.FiniteSet(*ys) if len(ys) > 1 else ys[0], NAME)
    yield Answer(eq, NAME)
