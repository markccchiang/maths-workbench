"""Ask Maxima, a separate algebra system."""
import random

import mpmath as mp
import sympy as sp

from .. import maxima
from ..fns import to_sympy
from ..problem import Answer
from ..sample import values

NAME = 'maxima'


def run(p, seconds=25, probe=None):
    d = p.data
    conds = p.conditions + p.assumed
    v = values(p.letters, conds, random.Random(3), whole={s for s in p.letters if s.is_integer}) or {}
    probe = {k: mp.mpf(int(z.p)) / int(z.q) for k, z in v.items()}
    from .everyday import TASKS, maxima_run
    if p.type in TASKS:
        yield from maxima_run(p, seconds, probe)
        return
    if p.type == 'ode':
        from .ode import maxima_run as ode_run
        yield from ode_run(p, seconds, probe)
        return
    if p.type == 'odes':
        from .odes import maxima_run as odes_run
        yield from odes_run(p, seconds, probe)
        return
    if p.type == 'matrix':
        from .matrix import maxima_run as matrix_run
        yield from matrix_run(p, seconds, probe)
        return
    if p.type == 'ilaplace':
        jobs = [(to_sympy(d['F']), d['s'], sp.Integer(0), d['t'], 'ilaplace')]
    elif p.type == 'transform':
        jobs = ([(to_sympy(d['f0']), d['x'], sp.Integer(0), d['s'], 'laplace')] if d['kind'] == 'laplace' else []) + \
               [(to_sympy(d['f']), d['x'], d['a'], d['b'], 'integral')]
    else:
        jobs = [(to_sympy(d['f']), d['x'], d.get('a'), d.get('b'), p.type)]
    for f, x, a, b, kind in jobs:
        try:
            yield Answer(maxima.integrate(f, x, a, b, conds, probe, (seconds - 1) / len(jobs), kind), NAME)
        except maxima.NoAnswer:
            continue
