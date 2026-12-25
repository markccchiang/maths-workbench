"""Wrong answers must never be marked verified."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sympy as sp
from gr.problem import Answer
from gr.reader import read


def damage(r, rng):
    """One plausible mistake."""
    ways = [lambda: -r, lambda: 2 * r, lambda: r / 2, lambda: r * sp.Rational(8, 7), lambda: r + sp.Rational(1, 100) * r]
    P = [p for p in r.atoms(sp.Pow) if p.exp.is_number]
    if P:
        p = rng.choice(sorted(P, key=str))
        ways += [lambda: r.xreplace({p: p.base**(p.exp + 1)}), lambda: r.xreplace({p: p.base**(p.exp + sp.Rational(1, 2))})]
    if r.is_Add:
        ways += [lambda: r - r.args[0], lambda: r - 2 * r.args[-1]]
    S = sorted(r.free_symbols, key=str)
    if S:
        s = rng.choice(S)
        ways += [lambda: r.subs(s, s + 1), lambda: r * s, lambda: r.subs(s, 2 * s)]
    F = sorted((f for f in r.atoms(sp.Function) if len(f.args) == 2 and not f.args[0].has(sp.Sum)), key=str)
    if F:
        f = rng.choice(F)
        ways += [lambda: r.xreplace({f: f.func(f.args[0] + 1, f.args[1])})]
    return rng.choice(ways)()


def test_jump():
    """An antiderivative that jumps across a removable gap of the integrand is not checked, even though its
    derivative is right; one that jumps at a real pole is fine."""
    from gr.types.antiderivative import Checker as Anti
    p = read('int(sin(2*x)/cos(x), x)')                  # = 2 sin x, with a gap where cos x = 0
    x = p.data['x']
    bad = -2 * sp.cos(x) + sp.log(sp.cos(x)) - sp.log(-sp.cos(x))     # derivative right, but jumps by 2 pi i at pi/2
    assert Anti(p).check(Answer(bad, 'sympy', [])).level == 'no'
    assert Anti(p).check(Answer(-2 * sp.cos(x), 'sympy', [])).level == 'yes'
    q = read('int(tan(x), x)')
    assert Anti(q).check(Answer(-sp.log(sp.cos(q.data['x'])), 'sympy', [])).level == 'yes'
    print('an answer that jumps across a removable gap is not checked')


def test_repair():
    """Jumping answers are turned down, and their repaired forms pass; a jump that is simply wrong has no repair."""
    from gr.types.antiderivative import Checker as Anti
    for text, value, mended in (('int(1/(2+cos(x)), x)', '2*atan(tan(x/2)/sqrt(3))/sqrt(3)', True),
                                ('int(1/(2+sin(x)), x)', '2*atan((2*tan(x/2)+1)/sqrt(3))/sqrt(3)', True),
                                ('int(1/(5-4*cos(x)), x)', '2*atan(3*sin(x)/(cos(x)+1))/3', True),
                                ('int(1/(1+3*sin(x)^2), x)', '-atan(cot(x)/2)/2', True),
                                ('int(log(abs(x-1)), x)', '(x-1)*log(abs(x-1)) - x + log(x-1) - log(abs(x-1))', True),
                                ('int(x^2, x)', 'x^3/3 + 3*sign(x - 9/10)/2', False)):
        p = read(text)
        c = Anti(p)
        a = Answer(sp.sympify(value.replace('^', '**'), locals={'x': p.data['x']}, rational=True), 'x', [])
        assert c.check(a).level == 'no', (text, value)
        r = c.repaired(a)
        assert bool(r) == mended, (text, r)
        if r:
            assert r[0].steps and c.check(r[0]).level == 'yes' and c.confirm(c.check(r[0])).level == 'twice', text
    print('jumping answers are turned down, and repaired where they can be')


def test_letter():
    """An answer wrong only for a > 6/5 must meet such an a, also where the integrand is real on a narrow range only."""
    from gr.problem import TYPES, Answer
    from gr.reader import read
    for t, good in [('int(1/sqrt(a+b*x-c*x^2), x)', 'asin((2*c*x-b)/sqrt(4*a*c+b**2))/sqrt(c)'), ('int(exp(-a*x), x, 0, oo)', '1/a'),
                    ('sum(exp(-a*k), k, 0, oo)', '1/(1-exp(-a))'), ('laplace(exp(-a*t), t, s)', '1/(s+a)'), ('ilaplace(1/(s+a), s, t)', 'exp(-a*t)'),
                    ("dsolve(y' = -a*y, y(x), y(0)=1)", 'exp(-a*x)')]:
        p = read(t)
        names = {s.name: s for s in p.letters + [p.data[k] for k in ('x', 't') if k in p.data]}
        e = sp.sympify(good, locals=names)
        a = names['a']
        c = TYPES[p.type].checker
        assert c(p).check(Answer(e, 'x')).level == 'yes', t
        for part in (a - sp.Rational(6, 5) + sp.Abs(a - sp.Rational(6, 5)), sp.Rational(11, 20) - a + sp.Abs(a - sp.Rational(11, 20))):
            assert c(p).check(Answer(e * (1 + part / 2), 'x')).level not in ('yes', 'twice'), (t, part)
    print('answers wrong only for a large or a small letter are turned down')


if __name__ == '__main__':
    test_jump()
    test_repair()
    test_letter()
    print('ok')
