"""What the first and the second check have in common, tested from outside: the reader (both start from the formula it made), the
functions (both use their definitions), and wrong answers that once passed because both checks looked at the same places."""
import cmath
import math
import random
import re
import sys
import warnings
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
warnings.filterwarnings('ignore')

import mpmath as mp  # noqa: E402
import sympy as sp  # noqa: E402
from gr.fns import to_sympy  # noqa: E402
from gr.numeric import build  # noqa: E402
from gr.problem import TYPES, Answer  # noqa: E402
from gr.reader import read, split_conditions  # noqa: E402

PLAIN = {'sin': cmath.sin, 'cos': cmath.cos, 'tan': cmath.tan, 'exp': cmath.exp, 'ln': cmath.log, 'log': cmath.log, 'sqrt': cmath.sqrt, 'sinh': cmath.sinh, 'cosh': cmath.cosh,
         'tanh': cmath.tanh, 'atan': cmath.atan, 'asin': cmath.asin, 'acos': cmath.acos, 'arctan': cmath.atan, 'arcsin': cmath.asin, 'abs': abs, 'pi': math.pi, 'e': math.e, 'i': 1j,
         'cot': lambda z: 1 / cmath.tan(z), 'sec': lambda z: 1 / cmath.cos(z), 'csc': lambda z: 1 / cmath.sin(z), 'sech': lambda z: 1 / cmath.cosh(z), 'csch': lambda z: 1 / cmath.sinh(z),
         'coth': lambda z: 1 / cmath.tanh(z), 'asinh': cmath.asinh, 'acosh': cmath.acosh, 'atanh': cmath.atanh, 'gamma': lambda z: math.gamma(z.real if isinstance(z, complex) else z)}


def typed():
    """(problem, the formula as typed, the formula as read) for the committed problems and the examples of the guide."""
    T = []
    for P in sorted(HERE.glob('outside*.txt')):
        T += [l.split(None, 1)[1].split(' => ')[0].strip() for l in P.read_text(encoding='utf-8').splitlines() if l[:5] in ('dev  ', 'final')]
    T += re.findall(r"""['"]((?:int|sum|diff|limit|taylor|simplify|factor|expand|solve|laplace|mellin|fourier)\(.*?\))(?: for .*?)?['"][,)]""", (HERE.parent.parent / 'web' / 'help.js').read_text(encoding='utf-8'))
    for t in dict.fromkeys(T):
        body = split_conditions(t)[0]
        m = re.match(r'\w+\((.*)\)\s*$', body, re.S)
        if not m or '\\' in t or m[1][:1] in '[{':
            continue
        depth, first = 0, ''
        for c in m[1]:
            depth += (c in '([{') - (c in ')]}')
            if c == ',' and not depth:
                break
            first += c
        try:
            p = read(t)
        except Exception:
            continue
        d = p.data
        if p.type == 'inequality':
            continue                                             # tests/test_inequalities.py does these
        if p.type == 'solve':
            s = first.split('=')
            first, e = '(%s)-(%s)' % (s[0], s[1] if len(s) == 2 else '0'), d['eqs'][0]
        else:
            e = next((d[k] for k in ('f0', 'f', 'e') if isinstance(d.get(k), sp.Expr)), None)
        if e is not None:
            yield t, p, first, e


def test_reader():
    """The formula the reader made has the value that Python gives the typed text, also where it has none."""
    rng, done, skipped, holes = random.Random(4), 0, [], []
    for t, p, text, e in typed():
        try:
            code = compile(re.sub(r'(?<![\w.])(\d+)(?![\w.])', r'\1.0', text.replace('^', '**')), t, 'eval')
        except SyntaxError:
            skipped.append(t)                                    # 2x and the like: Python cannot read it
            continue
        names = {n for n in code.co_names if n not in PLAIN}
        F, ok = build(to_sympy(e)), 0
        S = {s.name: s for s in e.free_symbols}
        for k in range(12):
            v = {n: float([1, 2, 3][k % 3]) if k < 3 else rng.uniform(.2, 2.5) for n in names}
            try:
                y = complex(eval(code, {**PLAIN, '__builtins__': {}}, v))
            except NameError:
                skipped.append(t)
                break
            except TypeError:
                skipped.append(t)
                break
            except (ZeroDivisionError, ValueError, OverflowError):
                y = None
            try:
                z = complex(mp.mpmathify(F({s: mp.mpf(v[n]) for n, s in S.items()})))
                z = z if cmath.isfinite(z) and abs(z) < 1e14 else None
            except Exception:
                z = None
            if y is None or abs(y) > 1e14:
                if z is not None:
                    holes.append((t, v))
                continue
            if z is None or abs(y.imag) > 1e-9 * abs(y) and 'i' not in code.co_names:      # off the real range: conventions differ
                continue
            assert abs(y - z) <= 1e-8 * max(1, abs(y)), (t, v, y, z)
            ok += 1
        done += ok > 0
    print('reader: %d formulas agree with the typed text, %d could not be compared' % (done, len(set(skipped))))
    return holes, skipped


def area(f, a, b, n=4000):
    """Simpson's rule, nothing else."""
    h = (b - a) / n
    return h / 3 * (f(a) + f(b) + 4 * sum(f(a + (2 * k + 1) * h) for k in range(n // 2)) + 2 * sum(f(a + 2 * k * h) for k in range(1, n // 2)))


def total(f, n, start=0):
    return math.fsum(f(k) for k in range(start, n))


def test_functions():
    """Each function as typed, against its textbook definition worked out in plain Python."""
    s, c, pi, F = math.sin, math.cos, math.pi, math.factorial
    J = lambda n, z: total(lambda k: (-1)**k / F(k) / math.gamma(k + n + 1) * (z / 2)**(2 * k + n), 40)
    ray = lambda f, top=40: area(lambda t: f(t), 0, top, 40000)
    T = [
        ('J(2, 1.3)', J(2, 1.3)), ('J(1/3, 1.3)', J(1 / 3, 1.3)), ('I(2, 1.3)', total(lambda k: (.65)**(2 * k + 2) / F(k) / F(k + 2), 40)),
        ('K(0, 1.3)', area(lambda t: math.exp(-1.3 * math.cosh(t)), 0, 8)), ('K(1, 1.3)', area(lambda t: math.exp(-1.3 * math.cosh(t)) * math.cosh(t), 0, 8)),
        ('Y(1/3, 1.3)', (J(1 / 3, 1.3) * c(pi / 3) - J(-1 / 3, 1.3)) / s(pi / 3)),
        ('ellipk(0.6)', area(lambda t: 1 / math.sqrt(1 - .36 * s(t)**2), 0, pi / 2)), ('ellipe(0.6)', area(lambda t: math.sqrt(1 - .36 * s(t)**2), 0, pi / 2)),
        ('erf(0.7)', 2 / math.sqrt(pi) * area(lambda t: math.exp(-t * t), 0, .7)), ('erfc(0.7)', 1 - 2 / math.sqrt(pi) * area(lambda t: math.exp(-t * t), 0, .7)),
        ('erfi(0.7)', 2 / math.sqrt(pi) * area(lambda t: math.exp(t * t), 0, .7)),
        ('Gamma(2.4)', ray(lambda t: t**1.4 * math.exp(-t))), ('Gamma(2.4, 0.5)', area(lambda t: t**1.4 * math.exp(-t), .5, 40, 40000)), ('Beta(2.5, 3)', area(lambda t: t**1.5 * (1 - t)**2, 0, 1, 40000)),
        ('psi(2.4)', -0.5772156649015329 + total(lambda k: 1 / (k + 1) - 1 / (k + 2.4), 200000) + 1.4 / 200000), ('polygamma(1, 2.4)', total(lambda k: 1 / (k + 2.4)**2, 200000) + 1 / 200001.9),
        ('zeta(3)', total(lambda k: 1 / k**3, 20000, 1) + .5 / 20000**2), ('zeta(3, 0.4)', total(lambda k: 1 / (k + .4)**3, 20000) + .5 / 20000**2),
        ('Si(1.3)', area(lambda t: s(t) / t if t else 1, 0, 1.3)), ('si(1.3)', area(lambda t: s(t) / t if t else 1, 0, 1.3) - pi / 2),
        ('Ci(1.3)', 0.5772156649015329 + math.log(1.3) + area(lambda t: (c(t) - 1) / t if t else 0, 0, 1.3)),
        ('Ei(1.3)', 0.5772156649015329 + math.log(1.3) + area(lambda t: (math.exp(t) - 1) / t if t else 1, 0, 1.3)), ('li(1.3)', 0.5772156649015329 + math.log(math.log(1.3)) + area(lambda t: (math.exp(t) - 1) / t if t else 1, 0, math.log(1.3))),
        ('Shi(1.3)', area(lambda t: math.sinh(t) / t if t else 1, 0, 1.3)), ('Chi(1.3)', 0.5772156649015329 + math.log(1.3) + area(lambda t: (math.cosh(t) - 1) / t if t else 0, 0, 1.3)),
        ('Li(2, 0.4)', total(lambda k: .4**k / k**2, 80, 1)), ('H(5)', total(lambda k: 1 / k, 6, 1)), ('H(3, 0.4)', 8 * .064 - 12 * .4), ('P(3, 0.4)', (5 * .064 - 3 * .4) / 2),
        ('L(2, 0.4)', (.16 - 4 * .4 + 2) / 2), ('laguerre(2, 1, 0.4)', .08 - 3 * .4 + 3), ('T(3, 0.4)', 4 * .064 - 3 * .4), ('U(3, 0.4)', 8 * .064 - 4 * .4), ('gegenbauer(2, 0.7, 0.4)', -.7 + 2 * .7 * 1.7 * .16),
        ('hyp2f1(0.5, 1.2, 2.1, 0.4)', total(lambda k: math.gamma(k + .5) / math.gamma(.5) * math.gamma(k + 1.2) / math.gamma(1.2) * math.gamma(2.1) / math.gamma(k + 2.1) / F(k) * .4**k, 90)),
        ('hyp1f1(0.5, 2.1, 0.4)', total(lambda k: math.gamma(k + .5) / math.gamma(.5) * math.gamma(2.1) / math.gamma(k + 2.1) / F(k) * .4**k, 40)),
        ('hyperu(2, 1.5, 0.8)', ray(lambda t: math.exp(-.8 * t) * t * (1 + t)**(1.5 - 2 - 1), 60)),
        ('struveh(1, 1.3)', total(lambda k: (-1)**k / math.gamma(k + 1.5) / math.gamma(k + 2.5) * .65**(2 * k + 2), 30)), ('struvel(1, 1.3)', total(lambda k: 1 / math.gamma(k + 1.5) / math.gamma(k + 2.5) * .65**(2 * k + 2), 30)),
        ('pcfd(1, 0.8)', .8 * math.exp(-.16)), ('whitm(0.3, 0.5, 0.8)', .8 * math.exp(-.4) * total(lambda k: math.gamma(k + .7) / math.gamma(.7) / F(k + 1) / F(k) * .8**k, 40)),
        ('airyai(0.8)', area(lambda t: c(t**3 / 3 + .8 * t), 0, 12, 60000) / pi), ('binomial(7, 3)', 35), ('log10(1000)', 3), ('log2(8)', 3), ('cbrt(0.4)', .4**(1 / 3)), ('arccot(0.4)', pi / 2 - math.atan(.4)),
        ('sin^2(0.4)', s(.4)**2), ('factorial(5)', 120)]
    from gr import plain
    bad = []
    for t, y in T:
        z = complex(mp.mpmathify(build(to_sympy(plain.read(t)))({})))
        if abs(z - y) > (2e-2 if t.startswith('airy') else 1e-6) * max(1, abs(y)):
            bad.append((t, y, z))
    assert not bad, bad
    print('functions: %d agree with their definitions' % len(T))


def test_wrong():
    """Wrong answers that passed before 2026-12-20, because the checks looked at the same places. Each is offered with 12 seeds."""
    for t, w in (('limit(sin(pi*x), x, oo)', '0'), ('limit(x*sin(pi*x), x, oo)', '0'), ('limit(cos(2*pi/x), x, 0)', '1'), ('limit(atan(x), x, oo)', 'oo'),
                 ('limit(sqrt(x^2+x)-x, x, oo)', '0'), ('limit(1/ln(x), x, oo)', '1/1000'), ('limit(ln(x)*sin(x), x, oo)', 'oo'), ('limit((1+1/x)^x, x, oo)', '1'),
                 ('diff(abs(x)^3, x)', '3*x**2'), ('diff(sqrt(x^2)*x, x)', '2*x'), ('int(abs(x), x)', 'x**2/2'), ('simplify(sqrt(x^2)+x) for x real', '2*x')):
        for seed in range(12):
            p = read(t)
            x = p.data.get('x') or p.letters[0]
            K = TYPES[p.type].checker(p, seed=seed)
            v = K.check(Answer(sp.sympify(w, {'x': x}), 'test'))
            assert v.level in ('no', 'wrong'), (t, w, seed)
    for t, w in (('limit(ln(x), x, oo)', sp.oo), ('limit(1/ln(x), x, oo)', sp.Integer(0)), ('limit(ln(x), x, 0, +)', -sp.oo), ('limit(sin(x)/x, x, 0)', sp.Integer(1)), ('limit(x^(1/x), x, oo)', sp.Integer(1)),
                 ('limit((cos(x)-1+x^2/2)/x^4, x, 0)', sp.Rational(1, 24)), ('limit((sin(x)-x+x^3/6-x^5/120)/x^7, x, 0)', -sp.Rational(1, 5040))):
        p = read(t)
        assert TYPES[p.type].checker(p).check(Answer(w, 'test')).level == 'yes', t


def test_isolated():
    """The interval search finds what was left out, and confirms what is complete."""
    from gr.isolate import compare
    x = sp.Symbol('x', real=True)
    near = lambda S: lambda r, tol: any(abs(r - mp.mpf(s)) < tol for s in S)
    for f, S in ((x**2 - 2, [2**.5, -2**.5]), (sp.sqrt(x + 3) - 3 + 5 * x, [.24]), (sp.exp(x) - 3 * x, [0.6190612867359451, 1.5121345516578424]), ((x - 1)**2 * (x - sp.Rational(101, 100)), [1, 1.01]),
                 (sp.Abs(x - sp.Rational(1, 3)), [1 / 3]), (x * sp.log(x) - 1, [1.7632228343518967]), (1 / x - 2, [.5])):
        assert compare(f, x, {}, near(S)) == ('all', None), (f, compare(f, x, {}, near(S)))
        if f != (x - 1)**2 * (x - sp.Rational(101, 100)) and not f.has(sp.Abs):
            for s in S:
                k, r = compare(f, x, {}, near([q for q in S if q != s]))
                assert k == 'lost' and abs(r - s) < 1e-4, (f, s, k, r)


def test_cancelled():
    """A factor that cancels while the problem is read still leaves its hole."""
    from gr.latex import Bad
    for t in ('sum(k/k, k, 0, 5)', 'sum(k^2/k, k, 0, n)', 'sum(1/k, k, 0, 5)', 'sum((k-3)/(k-3), k, 1, oo)'):
        try:
            read(t)
        except Bad as e:
            assert 'no value' in str(e), e
        else:
            raise AssertionError(t)
    for t in ('sum(k/k, k, 1, 5)', 'sum(1/(k-3)^2, k, 4, oo)', 'sum(1/(2*k-1), k, 0, n)'):
        read(t)
    assert read('simplify((x-1)/(x-1))').data['gone'] and read('diff((x^2-x)/x, x)').data['gone'] == []


if __name__ == '__main__':
    h, s = test_reader()
    assert not h, h[:5]
    test_functions()
    test_wrong()
    test_isolated()
    test_cancelled()
    print('shared: all passed')
