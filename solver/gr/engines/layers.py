"""Double and triple integrals: the inner integral first, then the outer one (see gr/regions.py)."""
from .. import extras
from ..problem import Answer
from ..regions import Work, over_region, plain_names, solutions

NAME = 'layers'


class Told(str):
    """A sentence for "How it was found" that also carries the whole route for the worked steps."""
    route = ()


def sentence(route):
    kinds = [r['do'] for r in route]
    s = (next(r['how'] for r in route if r['do'] == 'change') if 'change' in kinds else 'describe the region by limits' if 'limits' in kinds else
         'change the order of integration' if 'turn' in kinds else 'change to polar coordinates' if 'polar' in kinds else
         'cut the region into pieces where the signs are fixed' if 'cut' in kinds else '')
    t = Told(s)
    t.route = route
    return t


def run(p, seconds=25, probe=None, turned=False):
    W = Work(p, seconds, turned)
    found = over_region(W) if p.type == 'region' else solutions(W, p.data['f'], p.data['lims'])
    for k, (v, route) in enumerate(found):
        yield Answer(plain_names(v, p), 'turned' if turned else NAME, [], '', [sentence(route)])
        if k == 2:
            return


def entries(kind='integral'):
    for h in extras.hooks('warm'):
        h(kind)
