"""Nonlinear differential equations by separating variables and substitutions (see gr/separate.py)."""
import sympy as sp

from ..clock import TimeUp, limit
from ..problem import Answer
from ..separate import NotThisKind, solve

NAME = 'separate'


def run(p, seconds=25, probe=None):
    try:
        with limit(seconds):
            value, conds, _ = solve(p.data)
        yield Answer(value, NAME, conds)
    except (NotThisKind, TimeUp, sp.PolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError, AttributeError, KeyError):
        return
