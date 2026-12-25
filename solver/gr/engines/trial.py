"""Linear differential equations by a trial solution (see gr/trial.py)."""
import sympy as sp

from ..clock import TimeUp, limit
from ..problem import Answer
from ..trial import NotThisKind, solve

NAME = 'trial'


def run(p, seconds=25, probe=None):
    try:
        with limit(seconds):
            from ..odemore import conditions
            b = conditions(p.data)
            if b:
                if b['kind'] == 'many':
                    yield Answer(b['value'], NAME)
                return
            r = solve(p.data)
            yield Answer(r['value'], NAME)
    except (NotThisKind, TimeUp, sp.PolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError):
        return
