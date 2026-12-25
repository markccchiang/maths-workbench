"""Problems asked in words (gr/phrases.py) are read as the command they stand for; other inputs are left alone."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gr.latex import Bad  # noqa: E402
from gr.phrases import phrase  # noqa: E402
from gr.reader import read  # noqa: E402

SAME = [('integrate x^3/(e^x-1) from 0 to infinity', 'int(x^3/(exp(x)-1), x, 0, oo)'), ('Find the integral of x³/(eˣ − 1) from 0 to infinity.', 'int(x^3/(exp(x)-1), x, 0, oo)'),
        ('x^3/(e^x - 1) from 0 to inf', 'int(x^3/(exp(x)-1), x, 0, oo)'), ('What is the integral of x^5/(e^x-1) dx from 0 to infinity?', 'int(x^5/(exp(x)-1), x, 0, oo)'),
        ('antiderivative of x^2 sin x', 'int(x^2*sin(x), x)'), ('integrate x^2 sin x', 'int(x^2*sin(x), x)'), ('indefinite integral of e^(a t) with respect to t', 'int(exp(a*t), t)'),
        ('integral of sin(ax)/x from 0 to infinity, a real', 'int(sin(a*x)/x, x, 0, oo) for a real'), ('integral of sin(ax)/x from 0 to infinity where a is real', 'int(sin(a*x)/x, x, 0, oo) for a real'),
        ('integral of exp(-a x) from 0 to infinity, a positive', 'int(exp(-a*x), x, 0, oo) for a>0'),
        ("solve y'' + 2y' + 5y = 0 with y(0)=1 and y'(0)=-1", "dsolve(y''+2*y'+5*y=0, y(x), y(0)=1, y'(0)=-1)"), ('solve x^2 - 5x + 6 = 0', 'solve(x^2-5*x+6=0, x)'),
        ('laplace transform of t sin(at)', 'laplace(t*sin(a*t), t, s)'), ('L{t sin(at)}', 'laplace(t*sin(a*t), t, s)'), ('laplace(t sin(a t))', 'laplace(t*sin(a*t), t, s)'),
        ('inverse laplace transform of 1/(s^2+1)', 'ilaplace(1/(s^2+1), s, t)'), ('fourier transform of exp(-x^2)', 'fourier(exp(-x^2), x, k)'),
        ('derivative of x^x', 'diff(x^x, x)'), ('second derivative of x^3 sin x', 'diff(x^3*sin(x), x, 2)'), ('differentiate x^x', 'diff(x^x, x)'),
        ('limit of sin(x)/x as x -> 0', 'limit(sin(x)/x, x, 0)'), ('limit as x approaches infinity of (1+1/x)^x', 'limit((1+1/x)^x, x, oo)'),
        ('sum of 1/n^2 from n=1 to infinity', 'sum(1/n^2, n, 1, oo)'), ('taylor series of tan x about 0 up to order 7', 'taylor(tan(x), x, 0, 7)'),
        ('plot e^(-x) cos 2x from 0 to 5', 'plot(exp(-x)*cos(2*x), x, 0, 5)'), ('factorise x^4+4', 'factor(x^4+4)')]
LEFT = ['int(x^2, x, 0, 1)', 'int(sin(a*x)/x, x, 0, oo) for a real', 'sin x = 1/2', 'x^2-3x+2>0 for x real', "y''+y=0, y(0)=1", r'\int_0^\infty \frac{x^3}{e^x-1}\,dx', 'sin x + cos x', 'cos(pi) + sin(pi/2)']


def test():
    for t, want in SAME:
        a, b = read(t), read(want)
        assert a.type == b.type and a.latex() == b.latex() and a.conditions == b.conditions, (t, phrase(t), a.type, b.type, a.latex(), b.latex())
    for t in LEFT:
        assert phrase(t) is None, (t, phrase(t))
    for t in ('what is the meaning of life', 'find the area under the curve please'):
        try:
            read(t)
        except Bad as e:
            assert 'as a command' in str(e), (t, e)
        else:
            raise AssertionError(t)


if __name__ == '__main__':
    test()
    print('ok')
