"""All real solutions of one equation in one unknown (see gr/roots.py)."""
from ..clock import TimeUp, limit
from ..problem import Answer
from ..roots import solve, system
from .everyday import defined

NAME = 'roots'


def run(p, seconds=25, probe=None):
    try:
        with limit(seconds):
            one = len(p.data['eqs']) == 1 and len(p.data['xs']) == 1
            for v, why in solve(p) if one else filter(None, [system(p)]):
                v, left = defined(v, p)
                if v is not None:
                    yield Answer(v, NAME, steps=why + left)
    except (TimeUp, ValueError, TypeError, NotImplementedError, ZeroDivisionError, AttributeError):
        return
