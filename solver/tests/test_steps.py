"""The worked steps of differential equations are tested statement by statement (gr/stepcheck.py).

    test_diffeq     solves the outside "dev" problems and the examples of the topic pages: no statement of their steps may fail,
                    and most must be read back
    test_damaged    one sign or digit changed in a formula of a step that passed: the check must notice
    test_known      steps written wrongly on purpose, among them a mistake the solver once made, are refused"""
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gr.reader import read  # noqa: E402
from gr.stepcheck import check  # noqa: E402

SOLVED = []


def problems():
    out = []
    for f in ('outside-ode.txt', 'outside-diffeq.txt'):
        for l in (HERE / f).read_text(encoding='utf-8').splitlines():
            if l.startswith('dev ') and 'dsolve' in l:
                out.append(l.split(None, 1)[1].split(' => ')[0].strip())
    for f in sorted((HERE.parents[1] / 'topics/diffeq').glob('*.txt')):
        out += re.findall(r'^example: (dsolve.*)$', f.read_text(encoding='utf-8'), re.M)
    return sorted(set(out))


def results():
    if not SOLVED:
        from gr.topics import solved
        P = problems()
        with ThreadPoolExecutor(6) as E:
            SOLVED.extend(zip(P, E.map(solved, P)))
    return SOLVED


def test_diffeq():
    n, V = 0, []
    for p, r in results():
        if r.get('withheld'):
            raise AssertionError('steps withheld: %s' % p)
        if not r.get('worked'):
            continue
        n += 1
        got = check(read(p), r)
        bad = [(t, why) for v, t, why in got if v == 'wrong']
        assert not bad, (p, bad)
        V += [v for v, _, _ in got]
    share = V.count('right') / len(V)
    assert share > .85, share
    print('%d problems with steps: %d statements tested and right, %d not read back (%.0f%% tested)' % (n, V.count('right'), V.count('unread'), 100 * share))


def damage(t, rng):
    """One sign or digit changed in a formula; not the sign of an arbitrary constant, which changes nothing."""
    spots = []
    for m in re.finditer(r'\$[^$]*\$', t):
        for k in re.finditer(r'(?<=[ {(])[+-](?= (?!C_|\\frac\{C|C\b))|(?<![_{\d])[2-9](?![\d}])', m.group()):
            spots.append(m.start() + k.start())
    if not spots:
        return None
    i = rng.choice(spots)
    c = t[i]
    return t[:i] + ({'+': '-', '-': '+'}[c] if c in '+-' else str(int(c) + 1)) + t[i + 1:]


def test_damaged():
    rng, caught, missed = random.Random(3), 0, []
    for p, r in results():
        if not r.get('worked'):
            continue
        P = read(p)
        good = {t for v, t, _ in check(P, r) if v == 'right'}
        paths = []

        def walk(ns, path):
            for i, n in enumerate(ns):
                paths.append(path + [i])
                walk(n['s'], path + [i])
        walk(r['worked'], [])
        for path in paths:
            W = json.loads(json.dumps(r['worked']))
            n = {'s': W}
            for i in path:
                n = n['s'][i]
            if n['t'] not in good:
                continue
            d = damage(n['t'], rng)
            if not d:
                continue
            n['t'] = d
            got = [v for v, t, _ in check(P, {**r, 'worked': W}) if t == d]
            if got and got[0] == 'wrong':
                caught += 1
            else:
                missed.append((p, d))
    share = caught / (caught + len(missed))
    assert share > .97, (share, missed[:5])
    print('%d of %d steps with one sign or digit changed are refused (%.1f%%); the others still hold, such as a sign before a free constant' % (caught, caught + len(missed), 100 * share))


KNOWN = [  # (problem, answer, a step written wrongly)
    ("dsolve(x*y' = x + y, y(x), y(1)=2)", 'x*(log(x) + 2)',
     r"In the form $y' + Py = Q$: $P = 0$ and $Q = \frac{x + y_{8000}}{x}$, so the factor is $\mu = 1$ and $\left(\mu y\right)' = \mu Q = \frac{x + y_{8000}}{x}$"),
    ("dsolve(y'' = -4*y, y(x))", 'C1*sin(2*x) + C2*cos(2*x)', r"Try $y = e^{rx}$. The characteristic equation is $r^{2} = 0$, with roots $r = 0\ (\text{twice})$"),
    ("dsolve(y'' = -4*y, y(x))", 'C1*sin(2*x) + C2*cos(2*x)', r"General solution: $y{\left(x \right)} = C_{1} \sin{\left(2 x \right)} + C_{2} \sin{\left(2 x \right)}$"),
    ("dsolve(y'' + y = tan(x), y(x))", 'x', r"Two solutions without the right side are $y_1 = \cos{\left(x \right)}$ and $y_2 = \sin{\left(x \right)}$, with the Wronskian $W = y_1 y_2' + y_2 y_1' = 1$"),
    ("dsolve(y' = x/y, y(x), y(0)=2)", 'sqrt(x**2 + 4)', r"Separate the variables: $\int y\,dy = \int 2 x\,dx$"),
    ("dsolve([x' = x + 2*y, y' = 3*x + 2*y], [x(t), y(t)])", '(x, y)',
     r"Write the system with a matrix: $\mathbf{z}' = A\mathbf{z}$ with $\mathbf{z} = \begin{bmatrix}x \\ y\end{bmatrix}$ and $A = \begin{bmatrix}1 & 2 \\ 2 & 3\end{bmatrix}$"),
]


def test_known():
    for p, answer, t in KNOWN:
        got = check(read(p), dict(plain=answer, worked=[dict(t=t, s=[])]))
        assert [v for v, _, _ in got] == ['wrong'], (p, got)
    print(len(KNOWN), 'steps written wrongly on purpose are refused')


GENERAL = [   # (problem, a statement that is right, the same with one number changed, or None where it must stay unread)
    ('int(x*exp(-3*x), x, 0, oo)', r'\int_0^{\infty} x e^{- 3 x}\,dx = \frac{1}{9}', r'\int_0^{\infty} x e^{- 3 x}\,dx = \frac{1}{8}'),
    ('fourier(exp(-2*abs(x)), x, k)', r'F(k) = \sqrt{\frac{2}{\pi}} \int_0^{\infty} e^{- 2 x} \cos{\left(k x \right)}\,dx',
     r'F(k) = \sqrt{\frac{2}{\pi}} \int_0^{\infty} e^{- 3 x} \cos{\left(k x \right)}\,dx'),
    ('fourierseries(x, x, -pi, pi)', r'\cos(\pi n) = \left(-1\right)^{n}', r'\cos(\pi n) = \left(-2\right)^{n}'),
    ('int(1/(sqrt(x)+x^(1/3)), x)', r'\frac{u^{3}}{u + 1} = u^{2} - u + 1 - \frac{1}{u + 1}', r'\frac{u^{3}}{u + 1} = u^{2} - u + 1 - \frac{1}{u + 2}'),
    ('int(x*cos(x^2), x)', r'du = 2 x\,dx', None),                       # a differential
    ('int(1/(x^2*sqrt(4-x^2)), x)', r'\sin t = \frac{x}{2}', None),       # a substitution, not an identity
    ('extrema(x*y, [x,y], x^2+y^2=1)', r'x^{2} + y^{2} = 1', None),         # a condition
    ('int(x*exp(-3*x), x, 0, oo)', r'\frac{d}{dx} \sin{\left(x \right)} = \cos{\left(x \right)}', None),     # the reader would take d/dx as a fraction
]


def test_general():
    """Statements of steps for other kinds: right ones pass, one changed number is refused, and what cannot be meant as an identity is not judged."""
    from gr import stepgeneral as G
    from gr.present import steps_tested
    for t, right, damaged in GENERAL:
        p = read(t)
        known = G.known_of(p, r'\frac{2 \sqrt{2}}{\sqrt{\pi} \left(k^{2} + 4\right)}' if t.startswith('fourier(') else None)
        if damaged is None:
            try:
                r = G.statement(right, G.Places(p, known))
                assert r is None, (t, right, r)
            except G.Unread:
                pass
            continue
        assert G.statement(right, G.Places(p, known))[0] == 'right', (t, right)
        assert G.statement(damaged, G.Places(p, known))[0] == 'wrong', (t, damaged)
    p = read('int(x*exp(-3*x), x, 0, oo)')
    bad = steps_tested(p, dict(worked=[dict(t='So $%s$' % GENERAL[0][2], s=[])], answer=r'\frac{1}{9}'))
    assert bad.get('withheld') and bad['worked'] == [], bad
    print(len(GENERAL), 'statements of other kinds are judged as meant, and a step with a wrong one is withheld')


if __name__ == '__main__':
    test_general()
    test_known()
    test_diffeq()
    test_damaged()
