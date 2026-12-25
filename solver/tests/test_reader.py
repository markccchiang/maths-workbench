"""What the reader must understand, and what it must refuse."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sympy as sp
import gr.types.integral
from gr.latex import Bad
from gr.reader import read
from gr import plain, latex
x, a, b, c = sp.symbols('x a b c')

SAME = [('int(exp(-a*x^2), x, 0, oo)', r'\int_0^\infty e^{-ax^2}\,dx'),
        ('int(sin(2x)/x, x, 0, inf)', r'\int_{0}^{\infty}\frac{\sin 2x}{x}\,\mathrm{d}x'),
        ('integrate(x^2*ln(x), (x, 0, 1))', r'\int_0^1 x^2 \ln x\,dx'),
        ('int(cosh((a+b+c)*x)/cosh(pi*x), x, 0, oo)', r'\int_0^\infty \dfrac{\cosh(a+b+c)x}{\cosh\pi x}dx'),
        ('int(J(0, a x) e^(-b x), x, 0, oo)', r'\int_0^\infty e^{-bx}\mathit{J}_{0}(ax)\,dx'),
        ('int(J(0, a x) e^(-b x), x, 0, oo)', r'\int_0^\infty e^{-bx}J_{0}(ax)\,dx'),
        ('∫_0^1 sqrt(1-x^2) dx', r'\int_0^1 \sqrt{1-x^2} dx'),
        ('int from 0 to pi sin x dx' if False else '∫ 0 to pi sin(x) dx', r'\int_0^\pi\sin x dx'),
        ('int(sin(x)^2 cos(3x), x, 0, pi/2)', r'\int_0^{\pi/2} \sin^2 x\cos 3x\,dx'),
        ('int(1/(1+x**2)^(3/2), x, -oo, oo)', r'\int_{-\infty}^{\infty}\frac{dx}{(1+x^2)^{3/2}}')]
REFUSE = ['', 'int(foo(x), x, 0, 1)', 'int(x+, x, 0, 1)', '__import__("os").system("ls")', 'int(x*(1, x, 0, 1)',
          'int(x, 2, 0, 1)', 'int(x, x, 0, x)', r'\int_0^1 \foo x dx', r'\int_0^1 f(x) dx', 'int(1/0, x, 0, 1)',
          'int(exec(x), x, 0, 1)', 'int(x.real, x, 0, 1)', r'\int_0^1\int xy dx dy', 'int(x, x, 0, 1) for a ~ 2', 'a' * 3000,
          'int(x, x, 0)', 'sum(1/k, k, 1)', 'sum(1/k, k, oo, 1)', 'sum(k, k, 1, k)', 'sum(1/k, 2, 1, oo)', r'\sum_{k=1}^{\infty} \frac{1}{k} + \sum_{j=1}^{\infty} \frac{1}{j^2}',
          'sum(1/k, k, 1/2, oo)']
TRAPS = [(r'\cos(n+1)x', sp.cos((sp.Symbol('n') + 1) * x)), (r'\sin x\cos x', sp.sin(x) * sp.cos(x)), (r'\ln x\,\dfrac{1}{x}', sp.log(x) / x),
         (r'\sin^{2}ax', sp.sin(a * x)**2), (r'\sin^{-1}x', sp.asin(x)), (r'e^{-x}x^23', 3 * sp.exp(-x) * x**2), (r'\cosh(a+b+c)x', sp.cosh((a + b + c) * x)),
         (r'\cos(ax)b', b * sp.cos(a * x)), (r'|x-1|', sp.Abs(x - 1)), (r'\sqrt[3]{x}', x**sp.Rational(1, 3))]
PLAIN = [('2x^2', 2 * x**2), ('-x^2', -x**2), ('x^-2', x**-2), ('2^x^2', 2**(x**2)), ('a/b c', a * c / b), ('sin^2(x)', sp.sin(x)**2), ('sin 2x', sp.sin(2 * x)),
         ('ax^2', a * x**2), ('1/2x', x / 2), ('e^(-x)', sp.exp(-x)), ('3!', sp.Integer(6)), ('√x', sp.sqrt(x)), ('|x|', sp.Abs(x)), ('π/2', sp.pi / 2)]


INDEFINITE = [('int(x*exp(-a*x), x)', r'\int x e^{-ax}\,dx'), ('int(1/(1+x^2), x)', r'\int \frac{dx}{1+x^2}'), ('∫ sin(x)^2 dx', r'\int \sin^2 x\,dx'),
              ('integral(sqrt(a^2-x^2), x)', r'\int\sqrt{a^2-x^2}\,\mathrm{d}x')]
SUMS = [('sum(1/k^2, k, 1, oo)', r'\sum_{k=1}^{\infty} \frac{1}{k^2}'), ('sum(x^k/k!, k=0..oo)', r'\sum_{k=0}^\infty \frac{x^k}{k!}'),
        ('Sum(k^2, (k, 1, n))', r'\sum_{k=1}^{n} k^2'), ('sum((-1)^n/(2n+1), n, 0, oo)', r'\sum_{n=0}^{\infty}\frac{(-1)^n}{2n+1}'),
        ('sum(1/(k^2+1), k, -oo, oo)', r'\sum_{k=-\infty}^{\infty}\frac{1}{k^2+1}')]


def test():
    for p, q in INDEFINITE:
        P, Q = read(p), read(q)
        assert P.type == Q.type == 'indefinite' and sp.simplify(P.data['f'] - Q.data['f']) == 0, (p, q)
    for p, q in SUMS:
        P, Q = read(p), read(q)
        assert P.type == Q.type == 'sum' and sp.simplify(P.data['f'] - Q.data['f']) == 0 and P.data['a'] == Q.data['a'] and P.data['b'] == Q.data['b'], (p, q, P.data, Q.data)
        assert P.data['x'].is_integer and P.data['x'] not in P.letters
    for p, q in SAME:
        P, Q = read(p), read(q)
        assert sp.simplify(P.data['f'] - Q.data['f']) == 0 and P.data['a'] == Q.data['a'] and P.data['b'] == Q.data['b'], (p, q, P.data, Q.data)
    for t in REFUSE:
        try: r = read(t)
        except Bad: continue
        assert False, ('should be refused', t[:50], r.data)
    for t, e in TRAPS: assert latex.read(t, var='x') == e, (t, latex.read(t, var='x'))
    for t in ('pi', 'Pi', 'PI', 'π'): assert plain.read('2%s' % t) == 2 * sp.pi, t
    for t, e in PLAIN: assert plain.read(t) == e, (t, plain.read(t))
    for t, kind in [('laplace(t^2, t, s)', 'transform'), ('fourier(exp(-x^2), x, k)', 'transform'), ('mellin(exp(-x), x)', 'transform'),
                    ('ilaplace(1/(s+1), s, t)', 'ilaplace'), ('diff(sin(x), x, 2)', 'derivative'), ('limit(sin(x)/x, x, 0)', 'limit'),
                    ('taylor(exp(x), x, 0, 4)', 'taylor'), ('simplify(sin(x)^2+cos(x)^2)', 'simplify'), ('factor(x^2-1)', 'factor'),
                    ('expand((x+1)^2)', 'expand'), ('solve(x^2=4, x)', 'solve'), ('solve([x+y=1, x-y=0], [x, y])', 'solve'),
                    ("dsolve(y''+y=0, y(x))", 'ode'), ("dsolve(y' = x*y, y(x), y(0)=1)", 'ode'), ("ode(diff(u,t,2)+u=0, u(t))", 'ode'),
                    ('det([[1,2],[3,4]])', 'matrix'), ('[[1,2],[3,4]]*[[0,1],[1,0]]', 'matrix'), ('eigenvalues([[a,1],[1,a]])', 'matrix'),
                    ('plot(sin(x), x, 0, pi)', 'plot'), ('plot([sin(x), cos(x)], x)', 'plot')]:
        assert read(t).type == kind, t
    P = read("dsolve(y'' + 3*y' = x, y(x), y(0)=1, y'(0)=2)"); assert P.data['n'] == 2 and len(P.data['ics']) == 2
    assert read("ode(diff(u,t,2)+u=0, u(t))").data['n'] == 2
    for t in ["dsolve(y = x, y(x))", "dsolve(y'''''''=0, y(x))", "dsolve(y'=y, y(x), y''(0)=1)", "dsolve(y'=y, y(x), y(0)=1, y(0)=2)",
              'det([[1,2],[3]])', 'det([[1,2,3]])', 'inverse([[1,2],[2,4]])', 'plot(sin(a*x), x)', 'plot(x, x, 2, 1)', 'plot([x,x,x,x,x], x)',
              'det([[' + ','.join(['1'] * 9) + ']*9])', '[[1,2],[3,4]]^(-1)*[[1,2],[2,4]]^(-1)']:
        try: r = read(t)
        except Bad: continue
        assert False, ('should be refused', t)
    for t in ['laplace(t, t, t)', 'laplace(s*t, t, s)', 'diff(x, x, 99)', 'limit(x, x)', 'solve(x=1=2, x)', 'taylor(x, x, 0, 99)', 'solve([x=1], [x, x])']:
        try: r = read(t)
        except Bad: continue
        assert False, ('should be refused', t)
    P = read('int(x^n*exp(-p*x), x, 0, oo) for p>0, n integer')
    assert len(P.letters) == 2 and any(s.is_integer for s in P.letters)
    P = read(r'\int_0^\infty e^{-ax}\sin bx\,dx \quad [a>0]'); assert len(P.conditions) == 1
if __name__ == '__main__':
    test(); print('ok')
