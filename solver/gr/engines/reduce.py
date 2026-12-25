"""Second-order equations without x, by y' = p(y) (see gr/reduce.py)."""
import sympy as sp

from ..clock import TimeUp, limit
from ..problem import Answer
from ..reduce import NotThisKind, solve

NAME = 'reduce'


def run(p, seconds=25, probe=None):
    try:
        with limit(seconds):
            found = solve(p.data, seconds - 2)
    except (NotThisKind, TimeUp, sp.PolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError, AttributeError, KeyError):
        return
    for ys, rel, _ in found:
        for y in ys:
            yield Answer(y, NAME)
        if len(ys) > 1:
            yield Answer(sp.FiniteSet(*ys), NAME)
        yield Answer(rel, NAME)
