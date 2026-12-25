"""Damaged answers to indefinite integrals, sums, transforms and everyday tasks must never be marked verified.
Uses the local libraries; the everyday problems are made up at random here."""
import random
import sys
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sympy as sp
from gr import extras
from gr.problem import Answer
from gr.types import antiderivative, everyday, sums, transform
from test_wrong import damage


def one(job):
    kind, t, seed = job
    rng = random.Random(seed)
    try:
        if kind == 'indefinite':
            p = antiderivative.make(t['f'], t['x'], t['cond'])
            Checker = antiderivative.Checker
        else:
            p = sums.make(t['f'], t['x'], t['a'], t['b'], t['cond'])
            Checker = sums.Checker
        back = {s: next((q for q in p.letters if q.name == s.name), s) for s in t['rhs'].free_symbols}
        back[t['x']] = p.data['x']
        good = t['rhs'].subs(back, simultaneous=True)
        bad = damage(good, rng)
        if bad.has(sp.nan, sp.zoo) or kind == 'indefinite' and not (bad - good).has(p.data['x']):
            return None                       # a constant added to an antiderivative is not a mistake
        c = Checker(p)
        if c.check(Answer(good, 'x')).level != 'yes':
            return None
        v = c.check(Answer(bad, 'x'))
        if v.level in ('yes', 'twice'):
            return (t['id'], str(good), str(bad))
        return True
    except (Exception, __import__('gr.clock', fromlist=['TimeUp']).TimeUp):
        return None


def one_transform(job):
    t, seed = job
    rng = random.Random(seed)
    try:
        if t['kind'] == 'laplace' and rng.random() < .5:
            p = transform.make('ilaplace', t['F'], t['s'], sp.Symbol('t'), t['cond'])
            good = t['f'].subs(t['x'], p.data['t'])
            Checker = transform.INVERSE.checker
        else:
            p = transform.make(t['kind'], t['f'], t['x'], t['s'], [c for c in t['cond']])
            good = t['F']
            Checker = transform.TYPE.checker
        back = {s: next((q for q in p.letters if q.name == s.name), s) for s in good.free_symbols}
        good = good.subs(back, simultaneous=True)
        if p.type == 'ilaplace':
            p.data['F'] = p.data['F'].subs({s: next((q for q in p.letters if q.name == s.name), s) for s in p.data['F'].free_symbols if s != p.data['s']})
        bad = damage(good, rng)
        if bad.has(sp.nan, sp.zoo) or bad == good:
            return None
        c = Checker(p)
        if c.check(Answer(good, 'x')).level != 'yes':
            return None
        v = c.check(Answer(bad, 'x'))
        return (t['id'], str(good), str(bad)) if v.level in ('yes', 'twice') else True
    except (Exception, __import__('gr.clock', fromlist=['TimeUp']).TimeUp):
        return None


X, A = sp.Symbol('x'), sp.Symbol('a')
PARTS = [X, X**2, sp.sin(X), sp.cos(2 * X), sp.exp(X), sp.exp(-A * X), sp.log(1 + X**2), sp.sqrt(1 + X), sp.atan(X), 1 / (1 + X), A * X + 1,
         sp.sinh(X), sp.besselj(0, X), sp.erf(X), (1 + X)**A]


def made(task, rng):
    """A random everyday problem as text."""
    pick = lambda: rng.choice(PARTS)
    f = rng.choice([lambda: pick() * pick(), lambda: pick() + pick(), lambda: pick().subs(X, pick()) if rng.random() < .5 else pick() / (2 + X**2)])()
    if task == 'derivative':
        return 'diff(%s, x, %d)' % (f, rng.randint(1, 3))
    if task == 'limit':
        f0 = f.subs(X, 0)
        if f0.has(sp.nan, sp.zoo, sp.oo):
            return None
        return 'limit((%s - (%s))/x, x, 0)' % (f, f0)
    if task == 'taylor':
        return 'taylor(%s, x, 0, %d)' % (f, rng.randint(2, 6))
    roots = [rng.randint(-5, 5) for _ in range(rng.randint(2, 4))]
    poly = sp.prod([X - r for r in roots]) * rng.choice([1, 2, X**2 + 1, X + A])
    if task == 'factor':
        return 'factor(%s)' % sp.expand(poly)
    if task == 'expand':
        return 'expand(%s)' % poly
    if task == 'simplify':
        return rng.choice(['simplify(%s)' % sp.expand(poly * (X + 7)) + '/(x+7)', 'simplify(sin(x)^2*(%s) + cos(x)^2*(%s))' % (f, f),
                           'simplify((%s)/(%s))' % (sp.expand(poly * (X - 9)), sp.expand((X - 9) * (X + 1)))])
    if rng.random() < .6:
        return 'solve(%s, x)' % sp.expand(sp.prod([X - r for r in set(roots)]) * rng.choice([1, X**2 + 1, X**2 - 2]))
    M = sp.Matrix(2, 2, lambda i, j: rng.randint(-4, 4))
    if M.det() == 0:
        return None
    u = sp.Matrix([rng.randint(-5, 5), rng.randint(-5, 5)])
    b = M * u
    return 'solve([%s*x + %s*y = %s, %s*x + %s*y = %s], [x, y])' % (M[0, 0], M[0, 1], b[0], M[1, 0], M[1, 1], b[1])


def one_everyday(job):
    task, seed = job
    rng = random.Random(seed)
    try:
        from gr.engines.everyday import sympy_run
        from gr.problem import TYPES
        from gr.reader import read
        text = made(task, rng)
        if not text:
            return None
        p = read(text)
        good = next(iter(sympy_run(p)), None)
        if good is None:
            return None
        good = good.value
        if task == 'solve':
            S = list(good.args)
            k = rng.randrange(len(S))
            bad = sp.FiniteSet(*(S[:k] + [damage(S[k], rng) if not isinstance(S[k], sp.Tuple) else sp.Tuple(*[damage(z, rng) for z in S[k]])] + S[k + 1:]))
        else:
            bad = damage(good, rng)
        if bad.has(sp.nan, sp.zoo) or bad == good:
            return None
        c = TYPES[p.type].checker(p)
        if c.check(Answer(good, 'x')).level != 'yes':
            return None
        v = c.check(Answer(bad, 'x'))
        return (text, str(good), str(bad)) if v.level in ('yes', 'twice') else True
    except (Exception, __import__('gr.clock', fromlist=['TimeUp']).TimeUp):
        return None


ODE_GENERAL = ["y' = {a}*y", "y'' + {a}*y = 0", "y'' - {a}*y' + y = 0", "y' + y = {a}*x", "y'' + y = {a}*sin(2*x)", "x*y' + y = {a}*x^2",
               "y''' - {a}*y' = 0", "y' = {a}*x*y", "y'' + 2*y' + {a}*y = exp(x)"]


def one_ode(job):
    seed, = job
    rng = random.Random(seed)
    try:
        from gr.engines.ode import sympy_run
        from gr.reader import read
        from gr.problem import TYPES
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import generated_ode
        if rng.random() < .5:
            r = generated_ode.one(rng)
            if not r or '*x' in r['text'].split('=')[0] or '(x' in r['text'].split('=')[0]:
                return None                     # constant coefficients only, which SymPy solves quickly
            text = r['text']
        else:
            text = 'dsolve(%s, y(x))' % rng.choice(ODE_GENERAL).format(a=rng.randint(2, 5))
        p = read(text)
        with __import__('gr.clock', fromlist=['limit']).limit(8):
            good = next(iter(sympy_run(p)), None)
        if good is None:
            return None
        good = good.value
        bad = damage(good, rng)
        if bad.has(sp.nan, sp.zoo) or bad == good:
            return None
        from gr.types.ode import function
        y, eq = function(p)
        try:
            with __import__('gr.clock', fromlist=['limit']).limit(8):
                still = sp.checkodesol(eq, sp.Eq(y, bad))[0]
            x = p.data['x']
            ok_ics = all(sp.simplify(bad.diff(x, k).subs(x, a) - v) == 0 for k, a, v in p.data['ics'])
        except Exception:
            return None
        if still and ok_ics:
            return None                       # still a solution: rescaling or shifting an arbitrary constant is not a mistake
        c = TYPES['ode'].checker(p)
        if c.check(Answer(good, 'x')).level != 'yes':
            return None
        v = c.check(Answer(bad, 'x'))
        if v.level == 'yes':
            v = c.confirm(v)
        return (text, str(good), str(bad)) if v.level in ('yes', 'twice') else True
    except (Exception, __import__('gr.clock', fromlist=['TimeUp']).TimeUp):
        return None


def spoil(v, rng):
    """Damage one part of a matrix answer."""
    if isinstance(v, sp.MatrixBase):
        M = sp.Matrix(v)
        i, j = rng.randrange(M.rows), rng.randrange(M.cols)
        M[i, j] = damage(M[i, j], rng) if M[i, j] != 0 else rng.choice([1, -1, sp.Rational(1, 2)])
        return sp.ImmutableMatrix(M)
    if isinstance(v, sp.Tuple):
        if not len(v):
            return sp.Tuple(sp.ImmutableMatrix([1, 0]))
        k = rng.randrange(len(v))
        z = v[k]
        if isinstance(z, sp.Tuple) and len(z) == 2 and not isinstance(z[0], sp.MatrixBase):       # (eigenvalue, multiplicity)
            z = sp.Tuple(damage(z[0], rng), z[1]) if rng.random() < .7 else sp.Tuple(z[0], z[1] + 1)
        elif isinstance(z, sp.Tuple) and len(z) == 3:                                                # (value, multiplicity, vectors)
            z = sp.Tuple(z[0], z[1], sp.Tuple(*[spoil(w, rng) for w in z[2]])) if rng.random() < .6 else sp.Tuple(damage(z[0], rng), z[1], z[2])
        else:
            z = spoil(z, rng)
        return sp.Tuple(*(list(v[:k]) + [z] + list(v[k + 1:])))
    if v.is_Integer and rng.random() < .5:
        return v + rng.choice([1, -1])
    return damage(v, rng)


def one_matrix(job):
    seed, = job
    rng = random.Random(seed)
    try:
        from gr.engines.matrix import sympy_run
        from gr.reader import read
        from gr.problem import TYPES
        k = rng.randint(2, 4)
        cells = lambda: [[rng.choice([rng.randint(-4, 5)] * 6 + ['a', 'b', '2*a', 'a+1']) for _ in range(k)] for _ in range(k)]
        M = cells()
        if rng.random() < .3:                       # a symmetric matrix, with real eigenvalues
            M = [[M[min(i, j)][max(i, j)] for j in range(k)] for i in range(k)]
        if rng.random() < .3:                       # a singular one
            M[-1] = list(M[0])
        text = str(M).replace("'", '')
        op = rng.choice(['det', 'inverse', 'transpose', 'rank', 'rref', 'nullspace', 'eigenvalues', 'eigenvectors', 'trace', 'charpoly', 'evaluate'])
        if op in ('eigenvalues', 'eigenvectors') and ('a' in text or 'b' in text or k > 3):
            return None
        text = '%s^2' % text if op == 'evaluate' else 'charpoly(%s, t)' % text if op == 'charpoly' else '%s(%s)' % (op, text)
        try:
            p = read(text)
        except Exception:
            return None
        with __import__('gr.clock', fromlist=['limit']).limit(20):
            good = next(iter(sympy_run(p)), None)
        if good is None:
            return None
        good = good.value
        bad = spoil(good, rng)
        if bad == good or bad.has(sp.nan, sp.zoo):
            return None
        c = TYPES['matrix'].checker(p)
        if c.check(Answer(good, 'x')).level != 'yes':
            return None
        v = c.check(Answer(bad, 'x'))
        return (text, str(good), str(bad)) if v.level in ('yes', 'twice') else True
    except (Exception, __import__('gr.clock', fromlist=['TimeUp']).TimeUp):
        return None


def test(kind, n=200):
    if kind == 'matrix':
        return run(kind, one_matrix, [(i + 9000,) for i in range(6 * n)], n)
    if kind == 'ode':
        return run(kind, one_ode, [(i + 5000,) for i in range(4 * n)], n)
    if kind in ('transforms', 'indefinite', 'sums'):          # known results that extra engines bring, damaged
        L = [t for h in extras.hooks('cases') for t in (h(kind) or [])]
        if not L:
            print(kind, 'skipped: no known results')
            return
    if kind == 'transforms':
        jobs = [(t, i) for i, t in enumerate(L * 6)]
        random.Random(99).shuffle(jobs)
        return run(kind, one_transform, jobs, n)
    if kind in everyday.ENGINES or kind in ('derivative', 'limit', 'taylor', 'simplify', 'factor', 'expand', 'solve'):
        return run(kind, one_everyday, [(kind, i) for i in range(6 * n)], n)
    random.Random(99).shuffle(L)
    run(kind, one, [(kind, t, i) for i, t in enumerate(L[:3 * n])], n)


def run(kind, fn, jobs, n):
    import multiprocessing
    done = []
    with Pool(8) as pool:
        it = pool.imap(fn, jobs, chunksize=1)
        for _ in jobs:
            try:
                r = it.next(timeout=90)      # a worker that died takes its job with it; do not wait for that forever
            except multiprocessing.TimeoutError:
                continue
            except StopIteration:
                break
            if r is not None:
                done.append(r)
            if len(done) >= n:
                break
        pool.terminate()
    slip = [r for r in done if r is not True]
    print(kind, len(done), 'damaged answers,', len(slip), 'marked verified', slip[:5])
    assert not slip and len(done) >= n


TASKS = ('derivative', 'limit', 'taylor', 'simplify', 'factor', 'expand', 'solve')


def quick():
    test('indefinite', 60)
    test('sums', 60)
    test('transforms', 60)
    for t in TASKS:
        test(t, 20)
    test('ode', 40)
    test('matrix', 60)


if __name__ == '__main__':
    for k in sys.argv[1:] or ('indefinite', 'sums', 'transforms') + TASKS + ('ode', 'matrix'):
        test(k)
    print('ok')
