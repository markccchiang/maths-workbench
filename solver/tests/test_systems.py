"""Systems of differential equations: reading, the check, damaged answers, worked steps and randomly made systems."""
import random
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sympy as sp
from gr.latex import Bad
from gr.odesystem import NotThisKind, solve
from gr.problem import Answer
from gr.reader import read
from gr.types.ode import constants
from gr.types.odes import Checker
from gr.worked import worked

warnings.filterwarnings('ignore')
READ = {"dsolve([x' = 2x + y, y' = x + 2y])": (['x', 'y'], 't', 2),
        "dsolve([x' = 2*x + y, y' = x + 2*y], [y(t), x(t)], x(0)=1, y(0)=0)": (['y', 'x'], 't', 2),
        "dsolve([x'(t) = y(t), y'(t) = -x(t)], x(t), y(t), [x(0)=1, y(0)=0])": (['x', 'y'], 't', 2),
        "dsolve([diff(u,x) = v, diff(v,x) = u], [u(x), v(x)])": (['u', 'v'], 'x', 2),
        "dsolve([x'' = y, y' = x], [x(t), y(t)])": (['x', 'y'], 't', 3),
        "dsolve(X' = [[1,2],[3,4]]*X, X(t), X(0)=[1,0])": (['x', 'y'], 't', 2),
        "dsolve(X' = [[1,2,0],[3,4,1],[0,0,a]] X + [t, 0, exp(t)])": (['x', 'y', 'z'], 't', 3)}
REFUSED = ["dsolve([x' = y], [x(t), y(t)])", "dsolve([x' = y, y = x], [x(t), y(t)])", "dsolve([x' = y, y' = x], [x(t), y(s)])", "dsolve([x' = y, y' = x], [x(t), y(t)], z(0)=1)",
           "dsolve([x' = y, y' = x], [x(t), y(t)], x'(0)=1)", "dsolve(X' = [[1,2,3],[3,4,5]]*X, X(t))", "dsolve([x' = y, y' = x], [x(t), y(t)], x(0)=1, x(0)=2)",
           "dsolve(X' = [[1,2],[3,4]]*X, X(t), X(0)=[1,0,0])"]
# problem, answer (or None), a word of the steps
CASES = [("dsolve([x' = x + 2*y, y' = 3*x + 2*y], [x(t), y(t)], x(0)=0, y(0)=-4)", '(-8*exp(4*t)/5+8*exp(-t)/5, -12*exp(4*t)/5-8*exp(-t)/5)', 'eigenvalues'),
         ("dsolve([x' = 3*x - 4*y, y' = x - y], [x(t), y(t)], x(0)=1, y(0)=0)", '((1+2*t)*exp(t), t*exp(t))', 'no further eigenvector'),
         ("dsolve([x' = x - 2*y, y' = 2*x + y], [x(t), y(t)], x(0)=1, y(0)=1)", '(exp(t)*(cos(2*t)-sin(2*t)), exp(t)*(sin(2*t)+cos(2*t)))', 'imaginary part'),
         ("dsolve([x' = y, y' = -x + sin(t)], [x(t), y(t)], x(0)=0, y(0)=0)", '(sin(t)/2-t*cos(t)/2, t*sin(t)/2)', 'unknown vectors'),
         ("dsolve([x' = -y, y' = x + 1/cos(t)], [x(t), y(t)], x(0)=0, y(0)=0)", '(-cos(t)*log(cos(t))-t*sin(t), t*cos(t)-sin(t)*log(cos(t)))', 'vary the constants'),
         ("dsolve([x'' = -2*x + y, y'' = x - 2*y], [x(t), y(t)], x(0)=1, x'(0)=0, y(0)=0, y'(0)=0)", '((cos(t)+cos(sqrt(3)*t))/2, (cos(t)-cos(sqrt(3)*t))/2)', 'further unknowns'),
         ("dsolve([x' = -x^2, y' = x*y], [x(t), y(t)], x(0)=1, y(0)=2)", '(1/(1+t), 2*(1+t))', 'solved first'),
         ("dsolve([x' = t*y, y' = t*x], [x(t), y(t)], x(0)=1, y(0)=0)", '(cosh(t**2/2), sinh(t**2/2))', 'new variable'),
         ("dsolve(X' = [[4,1],[-2,1]]*X, X(t), X(0)=[1,0])", '(2*exp(3*t)-exp(2*t), -2*exp(3*t)+2*exp(2*t))', 'eigenvalues'),
         ("dsolve([x' = 2*x + y, y' = x + 2*y], [x(t), y(t)])", '(C1*exp(3*t)+C2*exp(t), C1*exp(3*t)-C2*exp(t))', 'General solution')]


def make(p, text):
    return sp.Tuple(*sp.sympify(text, locals={'t': p.data['x'], **{s.name: s for s in p.letters}}))


def words(ns):
    return ' '.join(n['t'] + ' ' + words(n['s']) for n in ns)


def test():
    for t, (fs, x, n) in READ.items():
        d = read(t).data
        assert read(t).type == 'odes' and d['fs'] == fs and str(d['x']) == x and sum(d['n']) == n, t
    for t in REFUSED:
        try:
            read(t)
        except Bad:
            continue
        raise AssertionError('should be refused: ' + t)
    assert read("dsolve(y'' + y = 0, y(x))").type == 'ode' and read('[[1,2],[3,4]]').type == 'matrix'


def test_answers():
    bad = 0
    for t, ans, word in CASES:
        p = read(t)
        v = make(p, ans)
        C = Checker(p)
        a = C.check(Answer(v, 'sympy'))
        assert a.level == 'yes' and C.confirm(a).level == 'twice', t
        assert word in words(worked(p, Answer(v, 'system'))), (t, word)
        x = p.data['x']
        damage = [sp.Tuple(*v[:-1], v[-1] + sp.Rational(1, 10**6)), sp.Tuple(v[0] * sp.Rational(1001, 1000), *v[1:]), sp.Tuple(*reversed(v)), sp.Tuple(*[-z if i else z for i, z in enumerate(v)]),
                  sp.Tuple(*[z.subs(x, x + sp.Rational(1, 100)) if i else z for i, z in enumerate(v)]), sp.Tuple(v[0]), sp.Tuple(*v[:-1], v[-1] + sp.Symbol('C9'))]
        for w in damage:
            if t.endswith('[x(t), y(t)])') and (w == sp.Tuple(*reversed(v))):
                continue                                   # the same family: the system is symmetric
            assert C.check(Answer(w, 'sympy')).level not in ('yes', 'twice'), (t, w)
            assert not worked(p, Answer(w, 'sympy')), (t, w)
            bad += 1
    p = read(CASES[-1][0])
    for text in ('((C1+C2)*exp(3*t), (C1+C2)*exp(3*t))', '(C1*exp(3*t), C1*exp(3*t))', '(C1*exp(3*t)+0*C2, C1*exp(3*t))'):     # constants that are really one
        assert Checker(p).check(Answer(make(p, text), 'sympy')).level == 'no', text
    print('%d systems with steps; %d damaged answers refused' % (len(CASES), bad))


def test_random(n=60, seed=4):
    """Systems with small whole numbers: every one whose eigenvalues have a simple form is solved, and passes both checks."""
    rng = random.Random(seed)
    right = ['0', '0', '1', 't', 'exp(t)', 'exp(-2*t)', 'sin(t)', 'cos(2*t)', 't*exp(t)', 'exp(t)*cos(t)']
    done = no_form = 0
    for i in range(n):
        k = 2 if i % 3 else 3
        fs = 'xyz'[:k]
        A = [[rng.randint(-3, 3) for _ in fs] for _ in fs]
        eqs = ["%s' = %s + %s" % (f, ' + '.join('(%d)*%s' % (c, g) for c, g in zip(r, fs)), rng.choice(right)) for f, r in zip(fs, A)]
        ics = ', '.join('%s(0)=%d' % (f, rng.randint(-2, 2)) for f in fs) if i % 2 else ''
        # a row of zeros still has its derivative, so every system here can be read
        t = 'dsolve([%s], [%s]%s)' % (', '.join(eqs), ', '.join(f + '(t)' for f in fs), ', ' + ics if ics else '')
        p = read(t)
        lam = sp.Symbol('l')
        simple = sum(sp.roots(sp.Matrix(A).charpoly(lam).as_expr(), lam, cubics=False, quartics=False).values()) == k
        try:
            r = solve(p)
        except NotThisKind:
            assert not simple, t
            no_form += 1
            continue
        c = Checker(p)
        a = Answer(r['value'], 'system', r.get('conditions', []))
        v = c.check(a)
        assert v.level == 'yes', (t, r['value'], v.reason)
        assert c.confirm(v).level == 'twice', (t, r['value'], v.reason)
        assert len(constants(r['value'])) == (0 if ics else k) and not r['value'].has(sp.I), t
        done += 1
    print('%d random systems solved and checked twice, %d with eigenvalues of no simple form' % (done, no_form))


if __name__ == '__main__':
    test()
    test_answers()
    test_random()
