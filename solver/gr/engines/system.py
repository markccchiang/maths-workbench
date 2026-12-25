"""Systems of differential equations by eigenvalues, or one equation after the other (see gr/odesystem.py)."""
from ..clock import TimeUp, limit
from ..odesystem import solve
from ..problem import Answer
from ..trial import NotThisKind

NAME = 'system'


def run(p, seconds=25, probe=None):
    try:
        with limit(seconds):
            r = solve(p)
        yield Answer(r['value'], NAME, r.get('conditions', []))
    except (NotThisKind, TimeUp):
        return
