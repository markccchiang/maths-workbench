"""Maxima's results, questions and numbers. Skipped when Maxima is not installed."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sympy as sp
from gr import maxima
from gr.engines import maxima_engine
from gr.reader import read
from gr.types.integral import Checker

EXACT = ['int(exp(-a*x^2)*cos(b*x), x, 0, oo)', 'int(x^(s-1)*exp(-p*x), x, 0, oo)', 'int(1/(x^2+a^2), x, 0, oo)', 'int(x^2*ln(x), x, 0, 1)']
NUMBERS = [('int(sin(3x)/x, x, 0, oo)', sp.pi / 2), ('int(cos(2x)/(1+x^2), x, 0, oo)', sp.pi / 2 * sp.exp(-2)),
           ('int(J(0, x)*exp(-x), x, 0, oo)', 1 / sp.sqrt(2)), ('int(1/sqrt(1-x^2), x, 0, 1)', sp.pi / 2), ('int(exp(-x^2), x, -oo, oo)', sp.sqrt(sp.pi))]


def test():
    if not maxima.PATH:
        print('skipped: no Maxima')
        return
    for q in EXACT:
        p = read(q)
        A = list(maxima_engine.run(p, 15))
        assert A and Checker(p).check(A[0]).level == 'yes', (q, A)
    for q, r in NUMBERS:
        d = read(q).data
        y, e = maxima.number(d['f'], d['x'], d['a'], d['b'], {})
        assert abs(y - sp.N(r)) < 1e-8, (q, y)


if __name__ == '__main__':
    test()
    print('ok')
