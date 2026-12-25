"""Exact equations, integrating factors, homogeneous equations (also after a shift), Clairaut's equation and y' = p(y)
(gr/exact.py, gr/reduce.py), and the check of implicit answers F(x, y) = C, which must also refuse wrong ones."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sympy as sp  # noqa: E402
from gr import exact, reduce  # noqa: E402
from gr.problem import Answer  # noqa: E402
from gr.reader import read  # noqa: E402
from gr.types.ode import Checker  # noqa: E402

C1 = sp.Symbol('C1')


def ok(p, value):
    return Checker(p).check(Answer(value, 'test')).level == 'yes'


def test_methods():
    for t, how in [("dsolve((x^3-3*x*y^2+2) - (3*x^2*y-y^2)*y' = 0, y(x))", 'exact'),             # exact as it stands
                   ("dsolve(y^2 - (2*x*y + 3)*y' = 0, y(x))", 'exact'),                           # factor 1/y^4
                   ("dsolve(y/x + (y^3-log(x))*y' = 0, y(x))", 'exact'),                          # factor 1/y^2
                   ("dsolve(x - y*y' = (x*y' - y)/(x^2+y^2), y(x))", 'exact'),                    # real form, with atan
                   ("dsolve((x+exp(x/y)) + exp(x/y)*(1-x/y)*y' = 0, y(x), y(0)=2)", 'exact'),     # with a starting value
                   ("dsolve((x - 2*y + 5) + (2*x - y + 4)*y' = 0, y(x))", 'homogeneous'),         # after moving the origin
                   ("dsolve((4*x^2 + 3*x*y + y^2) + (4*y^2 + 3*x*y + x^2)*y' = 0, y(x))", 'homogeneous')]:
        p = read(t)
        e = exact.solve(p.data)[0] if how == 'exact' else exact.homogeneous(p.data)[0]
        assert not e.has(sp.I) and ok(p, e), (t, e)
    p = read("dsolve(y = x*y' + y'*log(y'), y(x))")
    assert ok(p, exact.clairaut(p.data))
    for t, want in [("dsolve(y'' - y'^2 + y'*(y - 1) = 0, y(x), y(0)=2, y'(0)=2)", 2 * sp.exp(sp.Symbol('x', real=True))),
                    ("dsolve(2*y*y'' + y^2 - y'^2 = 0, y(x), y(0)=1, y'(0)=1)", 1 + sp.sin(sp.Symbol('x', real=True)))]:
        p = read(t)
        found = [y for ys, _, _ in reduce.solve(p.data) for y in ys]
        assert any(sp.simplify(y - want) == 0 for y in found), (t, found)
    for t in ["dsolve(x*y' = y, y(x))", "dsolve(y'' + y = 0, y(x))"]:              # not of these kinds: left to the others
        p = read(t)
        try:
            reduce.solve(p.data) if "''" in t else exact.clairaut(p.data)
        except (exact.NotThisKind, reduce.NotThisKind):
            continue


def test_implicit_check():
    p = read("dsolve(y^2 - (2*x*y + 3)*y' = 0, y(x))")
    x, Y = p.data['x'], p.data['Y'][0]
    assert ok(p, sp.Eq((x * Y + 1) / Y**3, C1))
    for wrong in (sp.Eq((x * Y + 2) / Y**3, C1), sp.Eq((x * Y + 1) / Y**2, C1), sp.Eq(x * Y, 1)):
        assert not ok(p, wrong), wrong
    p = read("dsolve(y''*y^3 = 1, y(x), y(1/2)=1, y'(1/2)=1)")                       # second order, x and y together
    x, Y = p.data['x'], p.data['Y'][0]
    assert ok(p, sp.Eq(2 * Y**2 - 4 * x**2, 1))
    assert not ok(p, sp.Eq(2 * Y**2 - 3 * x**2, sp.Rational(5, 4)))                # meets y(1/2) = 1, not the equation


def test_steps():
    """Each method shows its own steps, ending in the answer on the page."""
    from gr.present import tidy
    from gr.solve import solve
    from gr.worked import worked
    from gr.worked_methods import shown
    for t, says in [("dsolve(y^2 - (2*x*y + 3)*y' = 0, y(x))", 'integrating factor'),
                    ("dsolve((x - 2*y + 5) + (2*x - y + 4)*y' = 0, y(x))", 'Move the origin'),
                    ("dsolve(x*y' = y + sqrt(x^2 + y^2), y(x))", 'homogeneous'),
                    ("dsolve(y = x*y' + y'*log(y'), y(x))", "Clairaut"),
                    ("dsolve(2*y*y'' + y^2 - y'^2 = 0, y(x), y(0)=1, y'(0)=1)", "p(y)")]:
        p = read(t)
        r = solve(p, 40, None, patience=2)
        a = tidy(r['answer'], r['checker'])
        ns = worked(p, a)
        text = ' '.join(n['t'] for n in ns)
        assert says in text, (t, text)
        v = a.value
        last = shown(v.lhs if isinstance(v, sp.Eq) else v, p.data)
        assert last in ns[-1]['t'] + ns[-2]['t'], (t, ns[-1]['t'], last)


if __name__ == '__main__':
    test_methods()
    test_implicit_check()
    test_steps()
    print('ok')
