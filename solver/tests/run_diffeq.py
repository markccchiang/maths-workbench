"""The problems of tests/outside-diffeq.txt.

    run_diffeq.py --references        checks the references with mpmath and plain arithmetic, without the solver
    run_diffeq.py dev|final           what the solver makes of them: an answer is right when it passes the solver's check and agrees with the reference"""
import math
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mpmath as mp
HERE = Path(__file__).resolve().parent
FUNCTIONS = ('sqrt', 'exp', 'cos', 'sin', 'tan', 'atan', 'sinh', 'cosh')
EXACT = {**{n: getattr(mp, n) for n in FUNCTIONS}, 'ln': mp.ln, 'pi': mp.pi}
FLOAT = {**{n: getattr(math, n) for n in FUNCTIONS}, 'ln': math.log, 'pi': math.pi}


def lines(which=None):
    L = [l.split(None, 1) for l in (HERE / 'outside-diffeq.txt').read_text(encoding='utf-8').splitlines() if l and l[0] != '#']
    return [tuple(t.strip().split(' => ')) for half, t in L if which in (None, half)]


def split(t):
    out, deep = [''], 0
    for c in t:
        deep += (c in '([') - (c in ')]')
        if c == ',' and not deep:
            out.append('')
        else:
            out[-1] += c
    return [q.strip() for q in out]


def code(t):
    """y'' is read as y_2, y as y_0, and powers in Python's way."""
    t = re.sub(r"(?<![A-Za-z])([xyz])('+)", lambda m: '%s_%d' % (m[1], len(m[2])), t)
    return t.replace('^', '**')


def take(text):
    """(functions, variable, equations, conditions {(function, order): (place, value)}, end of the interval)"""
    body, _, span = text.partition(' for ')
    A = split(body[len('dsolve('):-1])
    if A[0].startswith("X'"):                                # X' = [[a,b],[c,d]]*X
        M = [split(q[1:-1]) for q in split(re.search(r'\[(\[.*\])\]', A[0])[1])]
        v = split(re.search(r'\[(.*)\]', A[2])[1])
        A = ['[' + ', '.join("%s' = (%s)*x + (%s)*y" % (n, *r) for n, r in zip('xy', M)) + ']', '[x(t), y(t)]', *('%s(0)=%s' % q for q in zip('xy', v))]
    unbox = lambda t: split(t[1:-1]) if t[0] == '[' else [t]
    F = [q[0] for q in unbox(A[1])]
    var = unbox(A[1])[0][2]
    conditions = {}
    for q in A[2:]:
        m = re.fullmatch(r"(\w)('*)\((.*?)\)=(.*)", q)
        conditions[m[1], len(m[2]), m[3]] = m[4]
    return F, var, [code(q) for q in unbox(A[0])], conditions, span.split('<')[-1]


def letters(e, F):
    """Plain y is y_0, but not where it is the variable."""
    return re.sub(r'(?<![A-Za-z_0-9])([%s])(?![A-Za-z_0-9])' % ''.join(F), r'\1_0', e)


def formula(text, want):
    """Put into the equations at four places, and into the conditions."""
    F, var, E, conditions, _ = take(text)
    mp.mp.dps = 40
    C = dict(C1=mp.mpf('.7'), C2=mp.mpf('-1.3'))
    Y = {f: (lambda q: lambda v: eval(q.replace('^', '**'), {'__builtins__': {}}, {**EXACT, **C, var: v}))(w) for f, w in zip(F, want.split('; '))}
    D = lambda f, k, v: mp.diff(Y[f], v, k) if k else Y[f](v)
    for v in map(mp.mpf, ('.31', '.57', '.83', '1.09' if 'sqrt(4' in want else '.92')):
        at = {'%s_%d' % (f, k): D(f, k, v) for f in F for k in range(4)}
        for e in E:
            l, r = (eval(letters(q, F), {'__builtins__': {}}, {**EXACT, var: v, **at}) for q in e.split('='))
            if abs(l - r) > 1e-15 * (1 + abs(l)):
                return 'differs'
    ok = all(abs(D(f, k, eval(a, {}, EXACT) * mp.mpf(1)) - eval(b, {}, EXACT)) < 1e-15 for (f, k, a), b in conditions.items())
    return 'agrees' if ok else 'differs'


def march(text, steps, s_end=None):
    """Runge-Kutta of order 4. With s_end, x is stretched near infinity: dx/ds = 1/(1 + |y| + ... + y^2 for an equation of first order)."""
    F, var, E, conditions, end = take(text)
    order = {f: max(k for k in range(1, 4) if '%s_%d' % (f, k) in ' '.join(E)) for f in F}
    state = [(f, k) for f in F for k in range(order[f])]
    right = {e.split('=')[0].strip(): compile(letters(e.split('=')[1].strip(), F), 'e', 'eval') for e in E}
    first = len(state) == 1

    def slope(v, z):
        at = {**FLOAT, var: v, **{'%s_%d' % q: w for q, w in zip(state, z)}}
        d = [z[i + 1] if k + 1 < order[f] else eval(right['%s_%d' % (f, order[f])], {'__builtins__': {}}, at) for i, (f, k) in enumerate(state)]
        g = 1 if s_end is None else 1 / (1 + (z[0]**2 if first else abs(z[0])))
        return g, [q * g for q in d]
    v, z = 0.0, [float(eval(conditions[f, k, '0'], {}, FLOAT)) for f, k in state]
    h = (s_end or float(end)) / steps
    for _ in range(steps):
        a, A = slope(v, z)
        b, B = slope(v + h * a / 2, [q + h * w / 2 for q, w in zip(z, A)])
        c, C = slope(v + h * b / 2, [q + h * w / 2 for q, w in zip(z, B)])
        d, D = slope(v + h * c, [q + h * w for q, w in zip(z, C)])
        v += h * (a + 2 * b + 2 * c + d) / 6
        z = [q + h * (i + 2 * j + 2 * k + l) / 6 for q, i, j, k, l in zip(z, A, B, C, D)]
    return v, [w for (f, k), w in zip(state, z) if k == 0]


def numbers(text, infinite):
    """The reference itself, from two step sizes that agree."""
    out = []
    for steps in (40000, 80000):
        if infinite:                                        # the rest of the way: y' ~ y^3 takes 1/(2 y^2), y'' ~ y^3 takes sqrt(2)/y
            v, (y,) = march(text, steps, 25.0)
            out.append([v + (math.sqrt(2) / y if "y''" in text else 1 / (2 * y * y))])
        else:
            out.append(march(text, steps)[1])
    assert all(abs(a - b) < 1e-9 * (1 + abs(b)) for a, b in zip(*out)), (text, out)
    return ('infinity ' if infinite else '') + ', '.join('%.9g' % q for q in out[1])


def reference(text, want):
    if ' for ' in text or want.startswith('infinity'):
        got = numbers(text, want.startswith('infinity'))
        return 'agrees' if got == want else 'differs: ' + got
    return formula(text, want)


def agrees(text, want, r):
    import sympy as sp
    F, var, *_ = take(text)
    names = {**{n: getattr(sp, n) for n in FUNCTIONS}, 'ln': sp.log, 'pi': sp.pi, 'E': sp.E, 'I': sp.I, var: sp.Symbol(var), **{'C%d' % i: sp.Symbol('C%d' % i) for i in range(1, 5)}}
    got = sp.sympify(r['plain'], locals=names)
    G = list(got) if isinstance(got, (list, tuple, sp.Tuple)) else [got]
    W = [sp.sympify(q.replace('^', '**'), locals=names) for q in want.split('; ')]
    if len(G) != len(W):
        return False
    C = lambda z: sorted({s for e in z for s in e.free_symbols if s.name[:1] == 'C'}, key=str)
    if len(C(G)) != len(C(W)):
        return False
    places = [sp.Rational(k, 100) for k in (31, 57, 83, 92)]
    row = lambda z, at: [complex(sp.N(e.subs(at).subs(names[var], v), 25)) for v in places for e in z]
    near = lambda a, b: all(abs(p - q) < 1e-9 * (1 + abs(q)) for p, q in zip(a, b))
    if not C(W):
        return near(row(G, {}), row(W, {}))
    zero = {c: 0 for c in C(W)}                             # some values of the constants must give the solver's solution
    left, base = row(G, {c: sp.Rational(3 * i + 2, 7) for i, c in enumerate(C(G))}), row(W, zero)
    M = [[a - b for a, b in zip(row(W, {**zero, c: 1}), base)] for c in C(W)]
    x = mp.lu_solve(mp.matrix(M).T, mp.matrix([a - b for a, b in zip(left, base)]))
    return near([b + sum(complex(x[j]) * M[j][i] for j in range(len(M))) for i, b in enumerate(base)], left)


def one(job):
    sys.path.insert(0, str(HERE.parent))
    from gr.topics import solved
    text, want = job
    t = time.time()
    r = solved(text)
    took, state = time.time() - t, r.get('state')
    calculated = ' for ' in text or want.startswith('infinity')
    if state == 'numeric' and calculated:
        words = ' '.join(r.get('words') or [])
        if want.startswith('infinity'):
            m = re.search(r'reaches infinity near \w = ([-\d.]+\d)', words)
            x = float(want.split()[1])
            return ('right' if abs(float(m[1]) - x) < 2e-3 * x else 'WRONG') if m else 'missed', text, words, took, 'numeric', 0
        row, end, w = r['plot']['table'][-1], float(take(text)[4]), [float(q) for q in want.split(', ')]
        ok = abs(row[0] - end) < 1e-6 * end and len(row) == len(w) + 1 and all(abs(p - q) < 1e-5 * max(abs(q), 1e-4) for p, q in zip(row[1:], w))
        return 'right' if ok else 'WRONG', text, str(row[1:]), took, 'numeric', 0
    if state != 'solved' or r.get('level') not in ('yes', 'twice'):
        return 'missed', text, '%s %s' % (state, r.get('error') or r.get('reason') or r.get('words') or ''), took, '', 0
    if calculated:
        return 'LOOK', text, r['plain'], took, r['level'], len(r.get('worked') or [])
    return 'right' if agrees(text, want, r) else 'WRONG', text, r['plain'], took, r['level'], len(r.get('worked') or [])


def run(which):
    with ProcessPoolExecutor(3) as pool:
        got = list(pool.map(one, lines(which)))
    for how, text, out, took, level, n in got:
        print('%-7s %-7s %2d steps %5.1fs  %s\n            %s' % (how, level, n, took, text, out[:200]))
    c = lambda h: sum(q[0] == h for q in got)
    print('%d problems: %d right, %d wrong, %d missed, %d to look at; %d checked twice, %d with steps' % (
        len(got), c('right'), c('WRONG'), c('missed'), c('LOOK'), sum(q[4] == 'twice' for q in got), sum(q[5] > 0 for q in got)))


if __name__ == '__main__':
    if sys.argv[1:] and sys.argv[1] in ('dev', 'final'):
        run(sys.argv[1])
        sys.exit()
    with ProcessPoolExecutor(4) as pool:
        L = lines()
        got = list(zip(pool.map(reference, *zip(*L)), L))
    for r, (t, w) in got:
        if r != 'agrees':
            print(r, ' ', t, '=>', w)
    print(sum(r == 'agrees' for r, _ in got), 'of', len(got), 'references agree')
    sys.exit(any(r != 'agrees' for r, _ in got))
