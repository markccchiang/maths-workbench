"""The problems of tests/outside-series.txt.

    run_series.py --references        checks the references with mpmath alone, without the solver
    run_series.py dev|final           what the solver makes of them: an answer is right when it passes the solver's check and agrees with the reference"""
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mpmath as mp
HERE = Path(__file__).resolve().parent
NAMES = {n: getattr(mp, n) for n in ('sqrt', 'exp', 'cos', 'sin', 'tan', 'atan', 'ln', 'sinh', 'pi')} | dict(abs=abs, max=lambda *a: max(a), sign=mp.sign, fac=mp.factorial, oo=mp.inf)


def lines(which=None):
    L = [l.split(None, 1) for l in (HERE / 'outside-series.txt').read_text(encoding='utf-8').splitlines() if l and l[0] != '#']
    return [t.split(' => ') for half, t in L if which in (None, half)]


def number(text, **at):
    return eval(re.sub(r'\bk!', 'fac(k)', text).replace('^', '**'), {'__builtins__': {}}, {**NAMES, **at})


def parts(text):
    """name, [arguments]"""
    name, rest = text.split('(', 1)
    out, depth = [''], 0
    for c in rest[:-1]:
        depth += (c == '(') - (c == ')')
        if c == ',' and not depth:
            out.append('')
        else:
            out[-1] += c
    return name, [q.strip() for q in out]


def reference(text, want):
    """'agrees', 'differs' or a remark for one to decide by hand."""
    name, A = parts(text)
    mp.mp.dps = 40
    if name == 'limit':
        f, w = (lambda x: number(A[0], x=x)), number(want)
        sides = [mp.mpf(10)**9] if A[2] == 'oo' else [number(A[2]) + h for h in ([mp.mpf(10)**-7] if len(A) > 3 else [mp.mpf(10)**-7, -mp.mpf(10)**-7])]
        return 'agrees' if all(abs(f(x) - w) < 1e-4 * (1 + abs(w)) for x in sides) else 'differs'
    if name == 'taylor':
        c, n = number(A[2]), int(A[3])
        h = [mp.mpf(q) / 1000 for q in (1, -2, 3)]           # the rest is of order h^(n + 1)
        return 'agrees' if all(abs(number(A[0], x=c + q) - number(want, x=c + q)) < 5 * abs(q)**(n + 1) for q in h) else 'differs'
    if name == 'fourierseries':
        a, b = number(A[2]), number(A[3])
        w, (mean, an, bn, *single) = 2 * mp.pi / (b - a), want.split('; ')
        single = dict(q.split('=') for q in single)
        I = lambda g: mp.quad(g, [a, (a + b) / 2, b])
        f = lambda x: number(A[0], x=x)
        bad = abs(I(f) / (b - a) - number(mean)) > 1e-12
        for n in range(1, 6):
            for k, c, trig in (('a', an, mp.cos), ('b', bn, mp.sin)):
                v = 2 / (b - a) * I(lambda x: f(x) * trig(n * w * x))
                bad = bad or abs(v - number(single.get('%s_%d' % (k, n), c), n=mp.mpf(n))) > 1e-12
        return 'differs' if bad else 'agrees'
    return 'by hand'


def agrees(text, want, r):
    name, A = parts(text)
    got = r['plain'].replace('**', '^').replace('log', 'ln').replace('Abs', 'abs')
    got = re.sub(r'\bE\b', 'exp(1)', got)
    if name == 'converges':
        return got == want or got == 'converges ' + want
    if name in ('limit', 'taylor'):
        return all(abs(number(got, x=q) - number(want, x=q)) < 1e-12 for q in (mp.mpf('.7'), mp.mpf('5.3')))
    G, W = got.split('; '), want.split('; ')
    g, w = ({q.split('=')[0]: q.split('=')[1] for q in z[3:]} for z in (G, W))
    for n in range(1, 8):
        for k, i in (('a', 1), ('b', 2)):
            key = '%s_%d' % (k, n)
            if abs(number(g.get(key, G[i]), n=mp.mpf(n)) - number(w.get(key, W[i]), n=mp.mpf(n))) > 1e-12:
                return False
    return abs(number(G[0]) - number(W[0])) < 1e-12


def one(job):
    sys.path.insert(0, str(HERE.parent))
    from gr.topics import solved
    text, want = job
    t = time.time()
    r = solved(text)
    if r.get('state') != 'solved' or r.get('level') not in ('yes', 'twice'):
        return 'missed', text, r.get('error') or r.get('state'), time.time() - t, '', 0
    return 'right' if agrees(text, want, r) else 'WRONG', text, r['plain'], time.time() - t, r['level'], len(r.get('worked') or [])


def run(which):
    with ProcessPoolExecutor(3) as pool:
        got = list(pool.map(one, lines(which)))
    for how, text, out, took, level, n in got:
        print('%-7s %-6s %2d steps %5.1fs  %-55s %s' % (how, level, n, took, text, out))
    c = lambda h: sum(q[0] == h for q in got)
    print('%d problems: %d right, %d wrong, %d missed; %d checked twice, %d with steps' % (len(got), c('right'), c('WRONG'), c('missed'), sum(q[4] == 'twice' for q in got), sum(q[5] > 0 for q in got)))


if __name__ == '__main__':
    if sys.argv[1:] and sys.argv[1] in ('dev', 'final'):
        run(sys.argv[1])
        sys.exit()
    got = [(reference(*q), *q) for q in lines()]
    for r, t, w in got:
        if r != 'agrees':
            print(r, ' ', t, '=>', w)
    print({r: sum(q[0] == r for q in got) for r in {q[0] for q in got}})
    sys.exit(any(q[0] == 'differs' for q in got))
