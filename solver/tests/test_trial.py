"""Trial solutions (gr/trial.py) and separated variables (gr/separate.py): the right answers, checked twice, with worked steps;
and equations it must decline."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sympy as sp
from gr.engines import separate, trial
from gr.problem import Answer
from gr.reader import read
from gr.types.ode import Checker
from gr.worked import separate_steps, trial_steps

SOLVED = ["dsolve(y'' = 1/x, y(x))",
          "dsolve(y'' - 3*y' + y = ln(x+2) - 3/(x+2) - 1/(x+2)^2, y(x), y(0)=ln(2), y'(0)=1/2)",
          "dsolve(y'' - 3*y' + y = ln(x+2) - 3/(x+2) - 1/(x+2)^2, y(x), y(0)=0, y'(0)=0)",
          "dsolve(y'' + y = sin(x), y(x))",
          "dsolve(y'' + 3*y' + 2*y = x*exp(-x), y(x), y(0)=1)",
          "dsolve(x^2*y'' + x*y' - 4*y = x^2, y(x))",
          "dsolve(y'' + a^2*y = cos(b*x), y(x))",
          "dsolve(y'' + 4*y = sin(x)^2, y(x), y(0)=0, y'(0)=0)",
          "dsolve(y' - y = sinh(2*x), y(x))",
          "dsolve(x*y' + y = 4*x^3, y(x), y(0)=0)",
          "dsolve(y''' - y' = x^2 + exp(x), y(x))"]
DECLINED = ["dsolve(y'' + y = 1/(x+1), y(x))", "dsolve(y' = y^2 + x, y(x))", "dsolve(y'' + y = tan(x), y(x))"]
SEPARATED = ["dsolve(y'' = 4*y*y', y(x))", "dsolve(y' = y - y^3, y(x))", "dsolve(y' = y^2 - 4, y(x), y(0)=0)", "dsolve(y' = sqrt(4-y^2), y(x))",
             "dsolve(y' = sqrt(y), y(x))", "dsolve(y' = 1 + y^2, y(x), y(0)=1)", "dsolve(y'' = -1/y^3, y(x), y(0)=1, y'(0)=1)", "dsolve(y' = x/y, y(x))",
             "dsolve(y' = y^2 - 1, y(x), y(0)=1)", "dsolve(y'' = y'^2/y, y(x))",
             "dsolve(y'' = 4 - y'^2, y(x), y(0)=0, y'(0)=0)", "dsolve(y'' = x*y'^2, y(x))", "dsolve(y'' = 1 + y'^2, y(x), y(0)=0, y'(0)=0)",
             "dsolve(y' + y/x = x^2*y^3, y(x))", "dsolve(y' + y = x*y^2, y(x))", "dsolve(y' + y = x*y^3, y(x), y(0)=-1)", "dsolve(y' = y + sqrt(y), y(x))",
             "dsolve(y' = y^2 - 4*x^2 + 2, y(x))", "dsolve(y' = y^2 - 2/x^2, y(x))", "dsolve(y' = y^2 - 4*x^2 + 2, y(x), y(0)=1)"]
RANGED = ["dsolve(y' = sqrt(4-y^2), y(x))", "dsolve(y' = sqrt(y), y(x))", "dsolve(y' = y + sqrt(y), y(x))"]
NOT_SEPARATED = ["dsolve(y' = x + y^2, y(x))", "dsolve(y'' = -sin(y), y(x))", "dsolve(y' = x*y, y(x))"]


def test():
    for t, engine, steps in [(t, trial, trial_steps) for t in SOLVED] + [(t, separate, separate_steps) for t in SEPARATED]:
        p = read(t)
        c = Checker(p)
        a = next(iter(engine.run(p)), None)
        assert a is not None, t
        v = c.check(a)
        assert v.level == 'yes' and c.confirm(v).level == 'twice', (t, a.value, v.level, v.reason)
        ns = steps(p, a)
        assert ns and all(n['t'].count('$') % 2 == 0 for n in ns), t
        if engine is separate:
            assert bool(a.conditions) == (t in RANGED), (t, a.conditions)
    for t in NOT_SEPARATED:
        assert not list(separate.run(read(t))), t
    for t in DECLINED:
        assert not list(trial.run(read(t))), t
    p = read("dsolve(y' = sqrt(4-y^2), y(x))")           # without its range this answer is wrong, and must be turned down
    a = next(iter(separate.run(p)))
    assert Checker(p).check(type(a)(a.value, 'x')).level not in ('yes', 'twice')
    from gr.types.plot import attach                     # +r and -r with a constant: nothing to draw; without one: a plot
    for t, drawn in (("dsolve(y' = x/y, y(x))", False), ("dsolve(y' = x/y, y(x), y(0)=2)", True)):
        p = read(t)
        assert bool(attach(p, next(iter(separate.run(p))))) == drawn, t
    print(len(SOLVED), 'equations solved by a trial solution,', len(SEPARATED), 'by separating variables;', len(DECLINED) + len(NOT_SEPARATED), 'declined')



def damaged(v, x):
    """Wrong versions of an answer, branch by branch."""
    B = list(v.args) if isinstance(v, sp.FiniteSet) else [v]
    C = sorted({c for b in B for c in b.free_symbols if c.name.startswith('C')}, key=str)
    for i, b in enumerate(B):
        out = [b + sp.Rational(1, 100), b * sp.Rational(101, 100), b.subs(x, 2 * x), b + x / 50] + [b.subs(c, 0) for c in C] + ([b.subs(C[-1], C[0])] if len(C) > 1 else [])
        for w in out:
            if w != b and not w.has(sp.nan, sp.zoo, sp.oo):
                yield sp.FiniteSet(*(B[:i] + [w] + B[i + 1:])) if len(B) > 1 else w


def test_damaged():
    """No damaged answer may pass, with the conditions the answer came with."""
    n = 0
    for t in SEPARATED:
        if t in ("dsolve(y'' = y'^2/y, y(x))", "dsolve(y'' = x*y'^2, y(x))"):     # a multiple, or a shift, is still a solution: not damage
            continue
        p = read(t)
        a = next(iter(separate.run(p)))
        for w in damaged(a.value, p.data['x']):
            v = Checker(p).check(Answer(w, 'separate', a.conditions))
            if v.level in ('yes', 'twice'):
                raise AssertionError((t, w, 'passed'))
            n += 1
    print(n, 'damaged answers with their own conditions, none passed')


if __name__ == '__main__':
    test()
    test_damaged()
