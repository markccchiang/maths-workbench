"""SymPy's and Maxima's answers to everyday tasks (see gr/types/everyday.py)."""
import sympy as sp

from .. import maxima
from ..fns import to_sympy
from ..problem import Answer

from ..types.everyday import TASKS  # noqa: E402


def by_sympy(p):
    d = p.data
    t = p.type
    if t == 'derivative':
        yield sp.diff(to_sympy(d['f']), d['x'], d['n'])
    elif t == 'limit':
        f, x, a = to_sympy(d['f']), d['x'], d['a']
        if d['side'] == '+-' and a not in (sp.oo, -sp.oo):
            r1, r2 = sp.limit(f, x, a, '+'), sp.limit(f, x, a, '-')
            if r1 == r2:
                yield r1
        else:
            yield sp.limit(f, x, a, d['side'] if a not in (sp.oo, -sp.oo) else '+')
    elif t == 'taylor':
        f, x, a, n = to_sympy(d['f']), d['x'], d['a'], d['n']
        yield sp.series(f, x, a, n + 1).removeO()
    elif t == 'simplify':
        e = to_sympy(d['e'])
        yield sp.simplify(e)
        yield sp.cancel(e)
        yield sp.factor(sp.cancel(e))
        yield sp.trigsimp(e)
        yield sp.powsimp(sp.simplify(sp.expand_log(e, force=False)))
    elif t == 'factor':
        yield sp.factor(to_sympy(d['e']))
    elif t == 'expand':
        yield sp.expand(to_sympy(d['e']), trig=True)
        yield sp.expand(to_sympy(d['e']))
    elif t == 'solve':
        xs = d['xs']
        if len(xs) == 1 and len(d['eqs']) == 1:
            from ..worked import exponentials
            r = exponentials(to_sympy(d['eqs'][0]), xs[0], 0)
            if r and r[1]:
                yield sp.FiniteSet(*r[1])
        S = sp.solve([to_sympy(e) for e in d['eqs']], xs, dict=True)
        if S and all(set(s) == set(xs) for s in S):
            yield sp.FiniteSet(*[sp.Tuple(*[s[x] for x in xs]) if len(xs) > 1 else s[xs[0]] for s in S])


def real_ones(r, p):
    """An unknown in an exponent gives infinitely many complex solutions, of which an engine lists a few at random: keep the
    real ones, and say so. (set, steps)"""
    if p.type != 'solve' or not isinstance(r, sp.FiniteSet) or len(r.args) < 2:
        return r, []
    xs = p.data['xs']
    if not any(q.exp.has(*xs) for e in p.data['eqs'] for q in e.atoms(sp.Pow, sp.exp) if q.is_Pow or isinstance(q, sp.exp)):
        return r, []
    complex_ = [s for s in r.args if sp.im(sp.N(sum(sp.sympify(v)**2 for v in s.args) if isinstance(s, sp.Tuple) else s)) != 0 or any(
        abs(sp.im(sp.N(v))) > 1e-12 for v in (s.args if isinstance(s, sp.Tuple) else [s])) ] if not r.free_symbols else []
    keep = [s for s in r.args if s not in complex_]
    if not complex_ or not keep:
        return r, []
    return sp.FiniteSet(*keep), ['Only real solutions are listed: $e^{z + 2\\pi i} = e^z$, so there are infinitely many complex ones']


def defined(r, p):
    """Without the solutions at which the equation has no value, because it divides by zero there. (set or None, steps)"""
    gone = p.data.get('gone') if p.type == 'solve' else None
    if not gone or not isinstance(r, sp.FiniteSet):
        return r, []
    xs, out = p.data['xs'], []
    for s in r.args:
        S = dict(zip(xs, s.args if isinstance(s, sp.Tuple) else [s]))
        if any(sp.simplify(to_sympy(g).subs(S)) == 0 for g in gone):
            out.append(s)
    if not out:
        return r, []
    keep = [s for s in r.args if s not in out]
    return (sp.FiniteSet(*keep) if keep else None), ['Left out, because the equation has no value there: $%s$' % ',\\ '.join(
        '%s = %s' % (', '.join(map(sp.latex, xs)), sp.latex(s)) for s in out)]


def sympy_run(p, seconds=25):
    seen = []
    try:
        for r in by_sympy(p):
            if r is None or r in seen or r.has(sp.Limit, sp.Derivative, sp.nan, sp.zoo, sp.AccumBounds):
                continue
            seen.append(r)
            r, left = defined(r, p)
            if r is None:
                continue
            r, why = real_ones(r, p)
            yield Answer(r, 'sympy', steps=why + left)
    except (NotImplementedError, ValueError, TypeError, sp.PolynomialError):
        return


def maxima_run(p, seconds=25, probe=None):
    d, t = p.data, p.type
    conds = p.conditions + p.assumed
    W = maxima.write
    if t in ('simplify', 'factor', 'expand'):
        e = to_sympy(d['e'])
        S = e.free_symbols
        bodies = {'simplify': ['fullratsimp(%s)', 'trigsimp(%s)', 'radcan(%s)', 'ratsimp(trigreduce(%s))'],
                  'factor': ['factor(%s)'], 'expand': ['expand(trigexpand(%s))', 'expand(%s)']}[t]
        jobs = [(S, lambda n, b=b: b % W(e, n)) for b in bodies]
    elif t == 'solve':
        eqs, xs = [to_sympy(e) for e in d['eqs']], d['xs']
        S = set(xs).union(*(e.free_symbols for e in eqs))
        if len(xs) == 1:
            body = lambda n: 'simplode(map(lambda([q],string(rhs(q))),solve([%s],[%s])),"@@")' % (
                ','.join(W(e, n) for e in eqs), W(xs[0], n))
        else:
            body = lambda n: 'simplode(map(lambda([s],simplode(map(lambda([q],string(rhs(q))),s),"##")),solve([%s],[%s])),"@@")' % (
                ','.join(W(e, n) for e in eqs), ','.join(W(x, n) for x in xs))
        jobs = [(S, body)]
    else:
        f, x = to_sympy(d['f']), d['x']
        S = f.free_symbols | {x} | (sp.sympify(d.get('a', 0)).free_symbols)
        if t == 'derivative':
            jobs = [(S, lambda n: 'diff(%s,%s,%d)' % (W(f, n), W(x, n), d['n']))]
        elif t == 'taylor':
            jobs = [(S, lambda n: 'ratdisrep(taylor(%s,%s,%s,%d))' % (W(f, n), W(x, n), W(d['a'], n), d['n']))]
        else:
            side = {'+': ',plus', '-': ',minus'}.get(d['side'], '')
            jobs = [(S, lambda n: 'limit(%s,%s,%s%s)' % (W(f, n), W(x, n), W(d['a'], n), side))]
    for S, body in jobs:
        try:
            line, names = maxima.ask(S, conds, body, probe or {}, (seconds - 1) / len(jobs))
        except maxima.NoAnswer:
            continue
        line = line.strip().strip('"')
        if not line or any(w in line for w in ('limit(', 'diff(', 'taylor(', '%r', '%c', 'und', 'ind', 'infinity', 'solve(')):
            continue
        try:
            if t == 'limit' and line in ('inf', 'minf'):
                r = sp.oo if line == 'inf' else -sp.oo
            elif t == 'solve':
                if not line.strip():
                    continue
                sols = []
                for one in line.split('@@'):
                    vals = [maxima.parse(z, names) for z in one.split('##')]
                    sols.append(sp.Tuple(*vals) if len(vals) > 1 else vals[0])
                r = sp.FiniteSet(*sols)
            else:
                r = maxima.parse(line, names)
        except Exception:
            continue
        r, why = real_ones(r, p)
        yield Answer(r, 'maxima', steps=why)
