"""Score the solver on a problem set.   run_solving.py SET dev|final [engines]

SET is rewritten or outside (definite integrals), or rewritten-indefinite, outside-indefinite, rewritten-sums, outside-sums, rewritten-transforms, outside-transforms, outside-everyday, outside-ode, generated-ode."""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sympy as sp
from gr import extras
from gr.paths import DATA
from gr.problem import Problem
from gr.reader import read
from gr.solve import solve
from gr.types import integral

HERE = Path(__file__).resolve().parent


def problems(which, part):
    if which.startswith('rewritten-'):
        from gr.types import antiderivative, sums, transform
        for r in json.loads((DATA / (which + '.json')).read_text(encoding='utf-8')):
            if r['set'] == part:
                f = sp.sympify(r['f'])
                if which.endswith('transforms'):
                    x = next((s for s in f.free_symbols if s.name in ('x', 's')), sp.Symbol('x'))
                    yield r['text'], transform.make(r['kind'], f, x, sp.Symbol('t' if r['kind'] == 'ilaplace' else 's')), r
                elif which.endswith('indefinite'):
                    x = next(s for s in f.free_symbols if s.name == 'x')
                    yield r['text'], antiderivative.make(f, x), r
                else:
                    k = next(s for s in f.free_symbols if s.name == 'k')
                    yield r['text'], sums.make(f, k, sp.sympify(r['a']), sp.sympify(r['b'])), r
        return
    if which.startswith('generated-'):
        for r in json.loads((DATA / (which + '.json')).read_text(encoding='utf-8')):
            if r['set'] == part:
                yield r['text'], read(r['text']), r
        return
    if which.startswith('outside'):
        for l in (HERE / (which + '.txt')).read_text(encoding='utf-8').splitlines():
            if l.startswith(part):
                yield l.split(None, 1)[1].strip(), read(l.split(None, 1)[1]), None
        return
    for r in json.loads((DATA / 'rewritten.json').read_text(encoding='utf-8')):
        if r['set'] == part:
            f, a, b = (sp.sympify(r[k]) for k in 'fab')
            x = next(s for s in f.free_symbols if s.name == 'x')
            p = integral.make(f, x, a, b)
            yield 'int(%s, x, %s, %s)' % (f, a, b), p, r


def outside(p, r, conds):
    """Is the reference point outside the conditions the answer states?"""
    import mpmath as mp
    from gr.numeric import cond
    at = {}
    if p.type == 'transform':
        at = {p.data['s']: mp.mpf(sp.Rational(r['at']).p) / sp.Rational(r['at']).q}
    elif p.type == 'sum':
        at = {s: mp.mpf(r['at'][s.name]) for s in p.letters if s.name in r.get('at', {})}
    try:
        if p.type == 'indefinite':
            ends = [{p.data['x']: mp.mpf(sp.Rational(r[k]).p) / sp.Rational(r[k]).q} for k in ('x1', 'x2')]
            return any(not cond(c)(at) for c in conds for at in ends if c.free_symbols <= set(at))
        return any(not cond(c)(at) for c in conds if c.free_symbols <= set(at))
    except Exception:
        return False


def wrong(p, ans, r, v, conds=()):
    """Is a checked answer wrong, judged by the number stored with the problem? Worked out with 40 digits."""
    import mpmath as mp
    from gr.numeric import value
    want = complex(r['value'].replace(' ', '').strip('()'))
    if outside(p, r, conds):
        return False                        # the answer does not claim to hold where the reference was taken
    try:
        with mp.workdps(40):
            if p.type == 'integral':
                got = complex(v.samples[0][1])
            elif p.type == 'transform':
                got = complex(value(ans, {p.data['s']: mp.mpf(sp.Rational(r['at']).p) / sp.Rational(r['at']).q}))
            elif p.type == 'ode':
                from gr.types.ode import branches
                at = mp.mpf(sp.Rational(r['at']).p) / sp.Rational(r['at']).q
                vals = [complex(value(b, {p.data['x']: at})) for b in branches(ans)]
                got = min(vals, key=lambda z: abs(z - complex(r['value'])))
            elif p.type == 'ilaplace':
                got = complex(value(ans, {p.data['t']: mp.mpf(r['at'])}))
            elif p.type == 'sum':
                got = complex(value(ans, {s: mp.mpf(r['at'][s.name]) for s in p.letters if s.name in r['at']}))
            else:
                x = p.data['x']
                F = lambda t: value(ans, {x: mp.mpf(sp.Rational(t).p) / sp.Rational(t).q})
                got = complex(F(r['x2']) - F(r['x1']))
    except Exception:
        return True
    return abs(want - got) > 1e-7 * max(abs(want), 1e-20)


def one(job):
    text, p, r, engines = job
    s = solve(p, 30, engines)
    v = s['verdict']
    ok = bool(v and v.level in ('yes', 'twice'))
    false = bool(ok and r and wrong(p, s['answer'].value, r, v, s['answer'].conditions))
    part = bool(ok and r and outside(p, r, s['answer'].conditions))
    return dict(text=text, kind=p.type, part=part, source=r and r['entry'], how=r and r['how'], ok=ok, level=v and v.level, false=false,
                engine=s['answer'] and ok and s['answer'].engine, entry=s['answer'] and ok and s['answer'].entry,
                value=str(s['answer'].value) if ok else None, steps=s['answer'].steps if ok else None,
                seconds=round(s['seconds'], 1), trouble=s['trouble'], numbers=len(s['numbers']))


def main():
    which, part = sys.argv[1:3]
    engines = sys.argv[3].split(',') if len(sys.argv) > 3 and not sys.argv[3].startswith('--') else None
    rows = []
    t0 = time.time()

    jobs = [q + (engines,) for q in problems(which, part)]
    if not jobs:
        print('no problems marked %s in %s' % (part, which))
        return
    with ProcessPoolExecutor(4) as ex:                    # time limits need a process each
        for r in ex.map(one, jobs):
            rows.append(r)
            print('OK  ' if r['ok'] else 'MISS', r['source'] or '', r['level'], r['engine'], r['entry'] or '', '%ss' % r['seconds'], r['text'][:110], r['trouble'][:1], flush=True)
    good = [r for r in rows if r['ok']]
    print('%d of %d solved (%d of them only on part of the range); extra engines %d, SymPy %d, Maxima %d, trial solution %d, separated %d, own methods %d; checked twice %d; wrong but marked verified %d; median %.1fs; total %ds' % (
        len(good), len(rows), sum(r['part'] for r in good), sum(r['engine'] in extras.ENGINES for r in good), sum(r['engine'] == 'sympy' for r in good), sum(r['engine'] == 'maxima' for r in good), sum(r['engine'] == 'trial' for r in good), sum(r['engine'] == 'separate' for r in good), sum(r['engine'] == 'closed' for r in good),
        sum(r['level'] == 'twice' for r in good), sum(r['false'] for r in rows), sorted(r['seconds'] for r in rows)[len(rows) // 2], time.time() - t0))
    kinds = sorted({r['kind'] for r in rows})
    if len(kinds) > 1:
        print('  by kind: ' + ', '.join('%s %d/%d' % (k, sum(r['ok'] for r in rows if r['kind'] == k), sum(r['kind'] == k for r in rows)) for k in kinds))
    name = '%s-%s-%s.json' % (which, part, '+'.join(engines or ['all']))
    (DATA / 'results').mkdir(parents=True, exist_ok=True)      # also in a fresh copy, which has no data/ yet
    (DATA / 'results' / name).write_text(json.dumps(rows, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
