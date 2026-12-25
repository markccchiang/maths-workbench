"""Integration: rules about any function, intervals split at changes of sign, slow decay with logarithms, and the substitutions with steps."""
import sys
from pathlib import Path

import mpmath as mp
import sympy as sp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gr.closed import NotThisKind, by_pieces
from gr.formulas import Wrong, test as formula
from gr.quad import by_logs
from gr.reader import read
from gr.worked import same
from gr.worked_indefinite import radicals, sec_sub, split_first, square_first, trig_sub

x = sp.Symbol('x')

HOLD = ['int(f(x)*d(g(x), x), x, a, b) = f(b)*g(b) - f(a)*g(a) - int(d(f(x), x)*g(x), x, a, b)', 'int(f(g(x))*d(g(x), x), x, a, b) = int(f(u), u, g(a), g(b))',
        'int(f(x), x, -a, a) = 0 for f odd', 'int(f(x), x, a, a + p) = int(f(x), x, 0, p) for f period p', 'd(int(f(t), t, a, g(x)), x) = f(g(x))*d(g(x), x)',
        'd(int(f(x, c), x, a, b), c) = int(d(f(x, c), c), x, a, b)', 'int(int(f(x, y), y, 0, x), x, 0, a) = int(int(f(x, y), x, y, a), y, 0, a)']
FAIL = ['int(f(x)*d(g(x), x), x, a, b) = f(b)*g(b) - f(a)*g(a) + int(d(f(x), x)*g(x), x, a, b)', 'int(f(g(x))*d(g(x), x), x, a, b) = int(f(u), u, a, b)',
        'int(f(x), x, -a, a) = 0', 'int(f(x), x, -a, a) = 0 for f even', 'int(f(x), x, a, b) = int(f(a + b - x), x, a, b) for f even',
        'int(int(f(x, y), y, 0, x), x, 0, a) = int(int(f(x, y), x, 0, y), y, 0, a)', 'int(f(x)*g(x), x, a, b) = int(f(x), x, a, b)*int(g(x), x, a, b)',
        '__import__("os") = 1', 'int(f(x), x, -a, a) = 0 for x odd', 'int(f(x), x, a, q) = 0']


def test_rules():
    for t in HOLD:
        formula('functions', t)
    for t in FAIL:
        try:
            formula('functions', t)
        except Wrong:
            continue
        raise AssertionError('not refused: ' + t)
    print(len(HOLD), 'rules about any function hold,', len(FAIL), 'wrong ones are refused')


def test_pieces():
    P = [('Abs(x**2-1)', 0, 3, [1]), ('Abs(sin(x)-cos(x))', 0, 'pi', ['pi/4']), ('exp(-Abs(x))', '-oo', 'oo', [0]), ('Max(x,x**2)', 0, 2, [1]),
         ('Min(x,1-x)', 0, 1, ['1/2']), ('sign(x**3-x)', -2, 3, [-1, 0, 1]), ('x*Abs(x-2)', 3, 5, []), ('Abs(log(x))', 0, 2, [1])]
    for f, a, b, cuts in P:
        f, a, b = sp.sympify(f, locals={'x': x}), sp.sympify(a), sp.sympify(b)
        want = mp.quad(sp.lambdify(x, f, 'mpmath'), [mp.mpf(str(sp.N(q, 20))) if q.is_finite else mp.inf * (1 if q > 0 else -1) for q in (a, *map(sp.sympify, cuts), b)])
        steps, v = by_pieces(f, x, a, b)
        assert abs(mp.mpf(sp.N(v, 20)) - want) < 1e-9, (f, v, want)
        assert len(steps) == (len(cuts) + 3 if cuts else 2), steps
    for f in ('x**2', 'Abs(x-a)', 'Abs(Abs(x)-1)'):
        try:
            by_pieces(sp.sympify(f, locals={'x': x}), x, sp.Integer(0), sp.Integer(1))
        except NotThisKind:
            continue
        raise AssertionError(f)
    print(len(P), 'integrals split where an inside changes sign')


def test_logs():
    c = lambda f: sp.lambdify(x, sp.sympify(f, locals={'x': x}), 'mpmath')
    for f, want in (('1/(x*log(x))', 'diverges'), ('1/(x*log(x)*log(log(x)))', 'diverges'), ('1/x', 'diverges'), ('log(log(x))/(x*log(x))', 'diverges'), ('1/(x*log(x)*log(log(x))**2)', 'logs'), ('1/(x*log(2*x)**2)', 'logs'), ('1/(x*log(x)**(5/4))', 'logs'), ('1/(x*sqrt(log(x)))', 'diverges'), ('1/(x*log(x)**2)', 'logs'), ('1/(x*log(x)**3)', 'logs')):
        v = by_logs(c(f), 0)
        # with a second logarithm "not known" is fair, a wrong verdict is not
        assert v == want or v is None and 'log(log' in f, (f, v)
    print('slow decay with logarithms: verdicts right')


def test_substitutions():
    S = [(radicals, '1/(sqrt(x)+x**(1/3))'), (radicals, 'x/(2*x+1)**(1/3)'), (trig_sub, '1/(x**2*sqrt(9-x**2))'), (trig_sub, '(x**2+9)**(-3/2)'), (trig_sub, '1/sqrt(x**2-4)'),
         (sec_sub, 'sqrt(x**2-4)/x'), (sec_sub, '1/(x**2*sqrt(x**2-9))'), (square_first, '(x**2+2*x+5)**(-3/2)'), (square_first, '(3+2*x-x**2)**(-3/2)')]
    for h, f in S:
        f = sp.nsimplify(sp.sympify(f, locals={'x': x}), rational=True)
        r = h(f, x, 0)
        assert r and len(r[0]) == 2 and same(sp.diff(r[1], x), f), (h.__name__, f)
    A = split_first((x + 7) / (x**2 - x - 6), x, 0)
    assert sp.expand(A[1] - 2 * sp.log(x - 3) + sp.log(x + 2)) == 0 and len(A[0][1]['s']) == 2, A
    for h, f in ((split_first, 'x/(x**2+1)**2'), (split_first, 'x+1'), (radicals, 'sin(x)'), (radicals, 'sqrt(x)+sqrt(x+1)'), (trig_sub, 'sqrt(-1-x**2)'), (trig_sub, 'x**2'), (square_first, 'sqrt(x**2+1)'), (sec_sub, 'sqrt(x**2+1)')):
        assert h(sp.sympify(f, locals={'x': x}), x, 0) is None, f
    print(len(S), 'substitutions give an antiderivative')


def test_bare_regions():
    for a, b in (('int(x*y, x>0, y>0, x+y<1)', 'int(x*y, [x,y], x>0, y>0, x+y<1)'), ('int(1, x^2+y^2+z^2<1)', 'int(1, [x,y,z], x^2+y^2+z^2<1)')):
        p, q = read(a), read(b)
        assert p.type == q.type and str(p.data) == str(q.data), (a, p.data, q.data)
    print('regions are read without the list of variables')


if __name__ == '__main__':
    for t in (test_rules, test_pieces, test_logs, test_substitutions, test_bare_regions):
        t()
