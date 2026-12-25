"""Equations and inequalities typed without a command, in plain notation and in LaTeX, read as the command they stand for."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sympy as sp  # noqa: E402
from gr.latex import Bad  # noqa: E402
from gr.reader import read  # noqa: E402

SAME = [("x^2=4", "solve(x^2=4, x)"), ("x^2-3*x+2>0", "solve(x^2-3*x+2>0, x)"), ("1<x^2<=4", "solve(1<x^2<=4, x)"), ("a*x+b=0", "solve(a*x+b=0, x)"),
        ("2x+1=7", "solve(2*x+1=7, x)"), ("sin(x)=1/2", "solve(sin(x)=1/2, x)"), ("sin(x)>1/2", "solve(sin(x)>1/2, x)"), ("exp(x)=3*x", "solve(exp(x)=3*x, x)"),
        ("(x-1)*(x+2)=(x+3)", "solve((x-1)*(x+2)=x+3, x)"), ("sin(x)*cos(x)=cos(x)", "solve(sin(x)*cos(x)=cos(x), x)"), ("abs(x-1)<=(2)", "solve(abs(x-1)<=2, x)"),
        ("x+y=10, x-y=2", "solve([x+y=10, x-y=2], [x, y])"), ("x+y=10 and x-y=2", "solve([x+y=10, x-y=2], [x, y])"), ("x+y=a, x-y=b", "solve([x+y=a, x-y=b], [x, y])"),
        ("x^2<9, x>1", "solve([x^2<9, x>1], x)"), ("x+y<4, y>x^2", "solve([x+y<4, y>x^2], [x, y])"), ("x^2+y^2<1", "solve([x^2+y^2<1], [x, y])"), ("t^2=2", "solve(t^2=2, t)"), ("x^2<a for a>0", "solve(x^2<a, x) for a>0"), ("x^2=a for a=4", "solve(x^2=4, x)"),
        ("log(x,2)=3", "solve(log2(x)=3, x)"), ("y''+y=0", "dsolve(y''+y=0, y(x))"), ("y'=x*y, y(0)=1", "dsolve(y'=x*y, y(x), y(0)=1)"), ("y''+y=0, y(0)=1, y'(0)=0", "dsolve(y''+y=0, y(x), y(0)=1, y'(0)=0)"),
        ("y'(x)=y(x)", "dsolve(y'=y, y(x))"), ("x''+x=0", "dsolve(x''+x=0, x(t))"), ("y'=t*y", "dsolve(y'=t*y, y(t))"), ("x'=y, y'=-x", "dsolve([x'=y, y'=-x], [x(t), y(t)])"),
        (r"x^2=4", "solve(x^2=4, x)"), (r"\frac{x^2}{2}=8", "solve(x^2/2=8, x)"), (r"$\sqrt{x+2}=x$", "solve(sqrt(x+2)=x, x)"), (r"\frac{2x+1}{x-3}\le 1", "solve((2*x+1)/(x-3)<=1, x)"),
        (r"\left|x-3\right|<2", "solve(abs(x-3)<2, x)"), (r"\sin x \geq \frac{1}{2}", "solve(sin(x)>=1/2, x)"), (r"e^{2x}-5e^{x}+6=0", "solve(exp(2*x)-5*exp(x)+6=0, x)"),
        (r"1<x^{2}\leq 4", "solve(1<x^2<=4, x)"), (r"\begin{cases} x+y=10 \\ x-y=2 \end{cases}", "solve([x+y=10, x-y=2], [x, y])"), (r"x^{2}<9,\quad x>1", "solve([x^2<9, x>1], x)"),
        (r"\ln x=1", "solve(ln(x)=1, x)"), (r"\left(x-1\right)\left(x+2\right)>0", "solve((x-1)*(x+2)>0, x)")]
KEPT = ["int(1/x, x, 1, 2)", r"\int_0^1 x\,dx", r"\sum_{k=1}^{\infty}\frac{1}{k^2}", "[[1,2],[3,4]]*[[5],[6]]", "sum(1/k^2, k=1, oo)", "plot(sin(x), x, 0, 1)", r"\int_0^\infty e^{-ax}\,dx \text{ for } a>0",
        "det([[a,b],[c,d]]) for a=1", "limit(sin(x)/x, x, 0)"]


def test():
    for t, want in SAME:
        if want is None:
            try:
                read(t)
            except Bad:
                continue
            raise AssertionError(t)
        a, b = read(t), read(want)
        assert a.type == b.type and a.latex() == b.latex() and a.conditions == b.conditions, (t, a.type, a.latex(), b.latex())
    for t in KEPT:
        assert read(t).type not in ('solve', 'inequality'), t
    for t, say in (("x!=3", 'an equation with ='), ("2=2", 'no unknown'), ("a*b=c", 'which letter'), ("x=", 'empty'), (r"x\neq 3", 'an equation with ='), ("x+y+z", 'not known'), ("x^2", 'not known'), ("x^2=4, x>0", 'not both')):
        try:
            read(t)
        except Bad as e:
            assert say in str(e), (t, e)
        else:
            raise AssertionError(t)
    print('bare: %d read as their commands' % len(SAME))


VALUES = [('cos(pi)', -1), ('cos(pi) + sin(pi/2)', 0), ('5!', 120), ('10!/(3!*7!)', 120), ('sqrt(8)', 2 * sp.sqrt(2)), ('gamma(1/2)', sp.sqrt(sp.pi)),
          ('exp(i*pi)', -1), ('value(pi)', sp.pi), ('2-5', -3), ('sin(1)', sp.sin(1)), ('x^2 + 1 for x=3', 10), ('a*b for a=2, b=5', 10),
          ('value(x^2, x=3)', 9), ('value(sin(x)/x, x=1/2)', 2 * sp.sin(sp.Rational(1, 2)))]


def test_values():
    """An expression with no letters is a value: worked out exactly, checked with mpmath, shown with 20 digits where it is no fraction."""
    from gr.topics import solved
    for t, want in VALUES:
        p = read(t)
        assert p.type == 'value', (t, p.type)
        r = solved(t)
        assert r['state'] == 'solved' and r['level'] in ('yes', 'twice'), (t, r)
        assert sp.simplify(sp.sympify(r['plain']) - want) == 0, (t, r['plain'])
    assert '0.84147098480789650665' in solved('sin(1)')['statement']
    assert '3.1415926535897932384626433832795028841971693993751' in solved('value(pi, 50)')['statement']
    line = solved('x^2+1 for x=3')['statement']
    assert line.startswith('x^{2} + 1 = ') and 'x = 3' in line, line
    assert read('int(x, x, 0, 1)').type == 'integral' and read('x^2=4').type == 'solve'
    for t, say in (('1/0', 'no value'), ('value(x+1)', 'no letters'), ('value(pi, 2000)', 'up to 1000 digits')):
        try:
            read(t)
        except Bad as e:
            assert say in str(e), (t, e)
        else:
            raise AssertionError(t)
    print('values: %d worked out and checked' % len(VALUES))


if __name__ == '__main__':
    test()
    test_values()
