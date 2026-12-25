"""Inequalities by signs between the points where the truth can change (see gr/inequality.py)."""
import sympy as sp

from ..clock import TimeUp, limit
from ..inequality import NotThisKind, cases, solve
from ..problem import Answer
from ..roots import FAIL

NAME = 'signs'


def run(p, seconds=25, probe=None):
    d = p.data
    try:
        with limit(seconds):
            if p.letters:
                for v, c in cases(p):
                    yield Answer(v, NAME, list(c))
            else:
                yield Answer(solve(d['rels'], d['x'], cut=d['gone'])['value'], NAME)
    except (NotThisKind, TimeUp, sp.PolynomialError, NotImplementedError, AttributeError) + FAIL:
        return


def sympy_run(p):
    d = p.data
    if p.letters or d.get('domain') is not None:
        return
    S = sp.S.Reals
    for (f, op) in d['rels']:
        S = S.intersect(sp.solve_univariate_inequality(sp.Rel(f, 0, op), d['x'], relational=False))
    if isinstance(S, (sp.Interval, sp.Union, sp.FiniteSet)) or S == sp.S.EmptySet or S == sp.S.Reals:
        yield Answer(S, 'sympy')
