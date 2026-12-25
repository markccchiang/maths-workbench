"""Where a function increases and decreases (gr/types/monotone.py): intervals known beforehand, each found by the solver
with steps and passing both checks; changed answers refused (an interval moved, joined where f has no value, left apart
where f is continuous, a direction turned round, a piece left out, a repeat with the wrong period); letters; and the
messages."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sympy as sp  # noqa: E402
from gr.latex import Bad  # noqa: E402
from gr.problem import Answer  # noqa: E402
from gr.reader import read  # noqa: E402

KNOWN = [('monotone(x^3 - 12*x, x)', 'increases on (-oo, -2) and (2, oo); decreases on (-2, 2)'),
         ('monotone(5 + 6*x - x^2)', 'increases on (-oo, 3); decreases on (3, oo)'),
         ('monotone((x - 1)^5, x)', 'increases on (-oo, oo)'),
         ('monotone(1/(x + 3), x)', 'decreases on (-oo, -3) and (-3, oo)'),
         ('monotone(x^2/(x - 1), x)', 'increases on (-oo, 0) and (2, oo); decreases on (0, 1) and (1, 2)'),
         ('monotone(x*exp(-x), x)', 'increases on (-oo, 1); decreases on (1, oo)'),
         ('monotone(log(x)/x, x)', 'increases on (0, E); decreases on (E, oo)'),
         ('monotone(sqrt(4 - x^2), x)', 'increases on (-2, 0); decreases on (0, 2)'),
         ('monotone(x^(2/3)*(x - 5), x)', 'increases on (2, oo); decreases on (0, 2)'),
         ('monotone(abs(x - 2), x)', 'increases on (2, oo); decreases on (-oo, 2)'),
         ('monotone(abs(x + 1) + abs(x - 3), x)', 'increases on (3, oo); decreases on (-oo, -1); is constant on (-1, 3)'),
         ('monotone(2*x - sin(2*x), x)', 'increases on (-oo, oo)'),
         ('monotone(cos(x), x)', 'increases on (2*pi*k - pi, 2*pi*k); decreases on (2*pi*k, 2*pi*k + pi); for every whole number k'),
         ('monotone(-cot(x), x)', 'increases on (pi*k, pi*k + pi); for every whole number k'),
         ('monotone(x + sign(x), x)', 'increases on (-oo, oo)'),
         ('monotone(sign(x)*abs(x)^(1/5) - x, x)', 'increases on (-5^(3/4)/25, 5^(3/4)/25); decreases on (-oo, -5^(3/4)/25) and (5^(3/4)/25, oo)')]
WRONG = [('monotone(x^3 - 12*x, x)', ((('-oo', '-2'), ('3', 'oo')), (('-2', '3'),), ())),           # an end moved
         ('monotone(x^3 - 12*x, x)', ((('-oo', '-2'),), (('-2', '2'),), ())),                       # a piece left out
         ('monotone(x^3 - 12*x, x)', ((('-2', '2'),), (('-oo', '-2'), ('2', 'oo')), ())),           # turned round
         ('monotone(1/(x + 3), x)', ((), (('-oo', 'oo'),), ())),                                    # joined where f has no value
         ('monotone((x - 1)^5, x)', ((('-oo', '1'), ('1', 'oo')), (), ())),                         # left apart where f is continuous
         ('monotone(abs(x + 1) + abs(x - 3), x)', ((('3', 'oo'),), (('-oo', '3'),), ())),            # the constant piece taken as falling
         ('monotone(cos(x), x)', ((('2*pi*k - pi/2', '2*pi*k'),), (('2*pi*k', '2*pi*k + pi/2'),), ())),   # the wrong period
         ('monotone(sqrt(4 - x^2), x)', ((('-3', '0'),), (('0', '2'),), ())),                       # out of the domain
         ('monotone(x + sign(x), x)', ((('-oo', '0'), ('0', 'oo')), (), ()))]                       # apart, though f jumps up through 0                       # out of the domain


def solved(text):
    from gr.present import cost
    from gr.solve import solve
    p = read(text)
    r = solve(p, 30, None, patience=2, cost=lambda q: cost(q, p.type, p))
    return p, r


def test_values():
    from gr.present import tidy
    from gr.types.monotone import text
    from gr.worked import worked
    for t, want in KNOWN:
        p, r = solved(t)
        assert p.type == 'monotone', t
        assert r['verdict'] and r['verdict'].level == 'twice', (t, r['verdict'] and r['verdict'].reason)
        a = tidy(r['answer'], r['checker'])
        got = text(a.value, False)
        assert got == want, (t, got)
        assert worked(p, a), t
    print(len(KNOWN), 'functions: where each increases and decreases found, with steps, and checked twice')


def test_wrong_refused():
    from gr.types.monotone import Checker
    X = {'k': sp.Symbol('k', integer=True), 'oo': sp.oo, 'pi': sp.pi}
    for t, bad in WRONG:
        p = read(t)
        C = Checker(p)
        v = sp.Tuple(*[sp.Tuple(*[sp.Tuple(sp.sympify(a, locals=X), sp.sympify(b, locals=X)) for a, b in I]) for I in bad])
        w = C.check(Answer(v, 'test'))
        if w.level in ('yes', 'twice'):
            w = C.confirm(w)
        assert w.level not in ('yes', 'twice'), (t, bad)
    print(len(WRONG), 'wrong answers refused')


def test_letters():
    from gr.types.monotone import text
    p, r = solved('monotone(x^2 - 2*b*x, x) for b > 0')
    assert r['verdict'] and r['verdict'].level in ('yes', 'twice'), r['verdict'] and r['verdict'].reason
    assert text(r['answer'].value, False) == 'increases on (b, oo); decreases on (-oo, b)', text(r['answer'].value, False)
    p, r = solved('monotone(exp(c/x), x) for c > 0')
    assert r['verdict'] and r['verdict'].level in ('yes', 'twice'), r['verdict'] and r['verdict'].reason
    assert text(r['answer'].value, False) == 'decreases on (-oo, 0) and (0, oo)', text(r['answer'].value, False)


def test_messages():
    for t, part in [('monotone(a*x + b)', 'which letter'), ('monotone(x^2, x, 1)', 'monotone(f, x)'), ('monotone(5, x)', 'does not change')]:
        try:
            read(t)
        except Bad as e:
            assert part in str(e), (t, str(e))
        else:
            raise AssertionError(t)


if __name__ == '__main__':
    test_values()
    test_wrong_refused()
    test_letters()
    test_messages()
    print('ok')
