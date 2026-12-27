"""The problems of tests/outside-check.txt: a test of the check itself.

    run_check.py --references     each right answer compared with the problem calculated with mpmath alone, without the solver, at
                                  letter values on both sides of every break; and each near miss shown to differ somewhere
    run_check.py dev|final        for each problem: the solver's check given the near miss (it must refuse it), the check given the right
                                  answer (it should accept it), and what the solver makes of the problem (compared with the right answer)

Reading the problems' letters and conditions is done here, with SymPy; break points of integrands are found with SymPy's solveset, only to
place quadrature cuts, so a wrong cut costs digits, not the verdict."""
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mpmath as mp
import sympy as sp

HERE = Path(__file__).resolve().parent
X, K, T, S, A, N = sp.symbols('x k t s a n')
H = sp.Heaviside
LOCALS = dict(x=X, k=K, t=T, s=S, a=A, n=N, heaviside=H, Heaviside=H, abs=sp.Abs, Abs=sp.Abs, ln=sp.log, max=sp.Max, min=sp.Min, oo=sp.oo, I=sp.I)
LETTER = [mp.mpf(q) for q in ('-3.7', '-2.3', '-1.4', '-0.6', '-0.25', '0.3', '0.55', '0.8', '1.2', '1.7', '2.4', '3.1', '4.6', '6.9', '9.5', '11.8')]
TOL = mp.mpf(10)**-8


def lines(which=None):
    out = []
    for l in (HERE / 'outside-check.txt').read_text(encoding='utf-8').splitlines():
        if l and l[0] != '#':
            half, rest = l.split(None, 1)
            problem, _, answers = rest.partition(' => ')
            right, _, miss = answers.partition(' ;; ')
            if which in (None, half):
                out.append((problem.strip(), right.strip(), miss.strip()))
    return out


def expr(text):
    return sp.sympify(text.replace('^', '**'), locals=LOCALS)


def parts(body):
    """Top-level arguments of kind(...)."""
    m = re.fullmatch(r'(\w+)\((.*)\)', body.strip())
    out, depth, cur = [], 0, ''
    for c in m[2]:
        depth += c in '([' and 1 or (c in ')]' and -1 or 0)
        if c == ',' and depth == 0:
            out.append(cur.strip())
            cur = ''
        else:
            cur += c
    return m[1], out + [cur.strip()]


def allowed(when):
    """A test of a letter value: the conditions after 'for'; positive when there are none, as in the solver."""
    if not when:
        return lambda v: v > 0
    if when.strip() == 'a real':
        return lambda v: True
    tests = []
    for c in re.split(r',|\band\b', when):
        bits = re.split(r'(<=|>=|<|>)', c.replace(' ', ''))
        for i in range(1, len(bits), 2):
            l, op, r = expr(bits[i - 1]), bits[i], expr(bits[i + 1])
            tests.append((l, op, r))

    def ok(v):
        for l, op, r in tests:
            L, R = float(l.subs(A, v)), float(r.subs(A, v))
            if not {'<': L < R, '>': L > R, '<=': L <= R, '>=': L >= R}[op]:
                return False
        return True
    return ok


def letters(problem, body):
    _, when = problem.partition(' for ')[::2]
    if not re.search(r'\ba\b', body):
        return [None]
    ok = allowed(when)
    return [v for v in LETTER if ok(float(v))]


def num(e, a=None):
    """e at the letter value a, with mpmath; Heaviside(0) = 1/2."""
    return mp.mpmathify(fn(e, [], a)())


def fn(e, var, a):
    """e as a function of var, with a given."""
    e = e.subs(A, sp.Float(str(a), 40)) if a is not None else e
    f = sp.lambdify(var, e, modules=[{'Heaviside': lambda z, *h: mp.mpf(1) if z > 0 else mp.mpf(0) if z < 0 else mp.mpf(1) / 2,
                                      'sign': mp.sign, 'floor': mp.floor, 'Abs': abs, 'Max': max, 'Min': min,
                                      'cot': mp.cot, 'acosh': mp.acosh}, 'mpmath'])
    return f


def cuts(f, x, lo, hi, a):
    """Where the integrand of f may break between lo and hi: zeros of the arguments of abs, sign, steps, floor, max and min."""
    g = f.subs(A, sp.nsimplify(str(a))) if a is not None else f
    out = set()
    args = []
    for q in g.atoms(sp.Abs, sp.sign, H):
        args.append(q.args[0])
    for q in g.atoms(sp.Max, sp.Min):
        args.append(q.args[0] - q.args[1])
    for q in g.atoms(sp.floor, sp.ceiling):
        args += [q.args[0] - j for j in range(-40, 41)]
    top = hi if hi != sp.oo else sp.Integer(60)
    bottom = lo if lo != -sp.oo else sp.Integer(-60)
    for z in args:
        try:
            r = sp.solveset(z, x, sp.Interval(bottom, top))
            if isinstance(r, sp.FiniteSet):
                out |= {mp.mpf(str(sp.N(q, 40))) for q in r if q.is_real}
        except Exception:
            pass
    return out


def definite(f, x, lo, hi, a):
    F = fn(f, x, a)
    lo_, hi_ = (mp.mpf(str(sp.N(q, 40))) if q.is_finite else (mp.inf if q == sp.oo else -mp.inf) for q in (lo, hi))
    pts = cuts(f, x, lo, hi, a)
    if mp.isinf(hi_):
        if abs(F(mp.mpf(200))) * 200 > mp.mpf(10)**-6:           # a slow tail, as sin(a x)/x: oscillating
            w = abs(a) if a is not None else 1
            base = sorted({lo_} | {q for q in pts if lo_ < q < 30} | {mp.mpf(30)})
            return mp.quad(F, base) + mp.quadosc(F, [base[-1], mp.inf], omega=w)
        grid = sorted({lo_} | {q for q in pts if q > lo_} | {mp.mpf(q) for q in (1, 2, 4, 8, 16, 32, 64)} | {mp.inf})
        return mp.quad(F, [q for q in grid if q >= lo_])
    grid = sorted({lo_, hi_} | {q for q in pts if lo_ < q < hi_} | {lo_ + (hi_ - lo_) * j / 16 for j in range(1, 16)})
    return mp.quad(F, grid)


def summed(f, k, lo, a):
    g = fn(f, k, a)
    if abs(g(mp.mpf(10**6))) * mp.mpf(10)**12 > 10**3:            # terms like 1/k: the mean of the partial sums from M to 2M
        M, s = 20000, mp.mpf(0)
        with mp.workdps(20):
            for j in range(int(lo), M):
                s += g(j)
            tot = mp.mpf(0)
            for j in range(M, 2 * M):
                s += g(j)
                tot += s
        return tot / M
    return mp.nsum(g, [int(lo), mp.inf])


def fourier(kind, f, x, k, a):
    F = fn(f, x, a)
    if f.has(sp.sin) and not f.has(sp.exp):
        # sin(a x)/x: cos(k x) sin(a x)/x = (sin((a+k) x) + sin((a-k) x)) / (2x); the integral of sin(b x)/x over the line is pi sign(b)
        I = lambda b: 2 * mp.quadosc(lambda z: mp.sin(b * z) / z, [0, mp.inf], omega=abs(b)) if b else 0
        return (I(a + k) + I(a - k)) / 2 / mp.sqrt(2 * mp.pi)
    slow = abs(F(mp.mpf(200))) * 200 > mp.mpf(10)**-6
    if slow:                                                      # x/(x^2+a^2): the halves, oscillating
        om = abs(k)
        c = mp.quadosc(lambda z: (F(z) + F(-z)) * mp.cos(k * z), [0, mp.inf], omega=om)
        s_ = mp.quadosc(lambda z: (F(z) - F(-z)) * mp.sin(k * z), [0, mp.inf], omega=om)
    else:
        half = [mp.mpf(q) for q in (0, .5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192)]
        grid = sorted({-q for q in half} | set(half)) + [mp.inf]
        grid = [-mp.inf] + grid
        c, s_ = mp.quad(lambda z: F(z) * mp.cos(k * z), grid), mp.quad(lambda z: F(z) * mp.sin(k * z), grid)
    return (c + mp.j * s_) / mp.sqrt(2 * mp.pi)


def laplace_of(F, s, kinks):
    pts = sorted({mp.mpf(0)} | {q for q in kinks if 0 < q < 90} | {mp.mpf(q) for q in (90, 150, 250, 400, 600)})
    return mp.quad(lambda t: F(t) * mp.exp(-s * t), pts)


def close(u, v, tol=TOL):
    return abs(u - v) <= tol * (1 + abs(v))


def compare(problem, right, cand):
    """Where cand and right differ, as (place, right value, cand value), or [] if they agree at every place.
    For the references (cand None) the right answer is compared with the problem itself."""
    body = problem.partition(' for ')[0]
    kind, P = parts(body)
    R = expr(right)
    C = expr(cand) if cand is not None else None
    bad = []
    mp.mp.dps = 30
    for a in letters(problem, body):
        if kind == 'int' and len(P) == 4:
            f, x, lo, hi = expr(P[0]), expr(P[1]), expr(P[2]), expr(P[3])
            if a is not None:
                lo, hi = (q.subs(A, sp.Float(str(a), 40)) for q in (lo, hi))
            want = definite(f, x, lo, hi, a) if C is None else num(R, a=a) if a is not None else num(R)
            got = num(R, a=a) if C is None and a is not None else num(R) if C is None else num(C, a=a) if a is not None else num(C)
            if not close(got, want, TOL if C is None else mp.mpf(10)**-12):
                bad.append((a, want, got))
        elif kind == 'sum':
            f, k, lo = expr(P[0]), expr(P[1]), expr(P[2])
            want = summed(f, k, lo, a) if C is None else num(R, a=a)
            got = num(R, a=a) if C is None else num(C, a=a)
            if not close(got, want, mp.mpf(10)**-6 if C is None else mp.mpf(10)**-12):
                bad.append((a, want, got))
        elif kind in ('fourier',):
            f, x = expr(P[0]), expr(P[1])
            for k in (mp.mpf(q) for q in ('-2.7', '-1.3', '-0.4', '0.5', '1.5', '2.6', '4.2')):
                want = fourier(kind, f, x, k, a) if C is None else num(R.subs(K, sp.Float(str(k), 40)), a=a)
                got = num((R if C is None else C).subs(K, sp.Float(str(k), 40)), a=a)
                if not close(got, want, mp.mpf(10)**-8 if C is None else mp.mpf(10)**-12):
                    bad.append(((a, k), want, got))
        elif kind == 'ilaplace':
            Fs = expr(P[0])
            if C is None:                                         # the Laplace transform of the right answer is the given function
                g = fn(R, T, a)
                for s in (mp.mpf(q) for q in ('1.3', '2.2', '3.7')):
                    want, got = num(Fs.subs(S, sp.Float(str(s), 40)), a=a), laplace_of(g, s, {a})
                    if not close(got, want):
                        bad.append(((a, s), want, got))
            else:
                for t in (mp.mpf(q) for q in ('0.2', '0.45', '0.9', '1.6', '2.8', '4.4', '7.3')):
                    want, got = num(R.subs(T, sp.Float(str(t), 40)), a=a), num(C.subs(T, sp.Float(str(t), 40)), a=a)
                    if not close(got, want, mp.mpf(10)**-12):
                        bad.append(((a, t), want, got))
        elif kind == 'int':                                       # an antiderivative: its increments are the integrals
            f, x = expr(P[0]), expr(P[1])
            G = fn(R if C is None else C, x, None)
            Rf = fn(R, x, None)
            pts = [mp.mpf(-6.3) + j * mp.mpf('0.41') for j in range(31)]
            for u, v in zip(pts, pts[1:]):
                want = definite(f, x, sp.Float(str(u), 40), sp.Float(str(v), 40), None) if C is None else Rf(v) - Rf(u)
                got = G(v) - G(u)
                if not close(got, want, mp.mpf(10)**-10):
                    bad.append(((u, v), want, got))
        elif kind == 'limit':
            f, x = expr(P[0]), expr(P[1])
            with mp.workdps(60):
                want = fn(f, x, a)(mp.mpf(10)**25) if C is None else num(R, a=a)
            got = num(R if C is None else C, a=a)
            if not close(got, want, mp.mpf(10)**-12):
                bad.append((a, want, got))
        elif kind == 'solve':
            lhs, rhs = (expr(q) for q in P[0].split('='))
            x = expr(P[1])
            g = fn(lhs - rhs, x, None)
            roots = sorted(complex(sp.N(q, 30)).real for q in R)
            if C is None:                                         # each root is a root, and no sign change of the sides is left out
                for q in roots:
                    if abs(g(mp.mpf(q))) > mp.mpf(10)**-12:
                        bad.append((q, 0, g(mp.mpf(q))))
                found = scan(g)
                for z in found:
                    if not any(abs(z - q) < 1e-6 for q in roots):
                        bad.append((z, 'a root not listed', 0))
            else:
                other = sorted(complex(sp.N(q, 30)).real for q in C)
                if len(other) != len(roots) or any(abs(u - v) > 1e-12 for u, v in zip(roots, other)):
                    bad.append((None, roots, other))
        if bad and C is not None:
            break
    return bad


def scan(g):
    """Real roots of g in [-30, 30]: sign changes of a continuous g, refined, and kept where g is near 0."""
    out, prev, xs = [], None, [mp.mpf(-30) + j * mp.mpf('0.0137') for j in range(4380)]
    for z in xs:
        try:
            v = g(z)
            v = v.real if isinstance(v, mp.mpc) and abs(v.imag) < 1e-20 else v
            if isinstance(v, mp.mpc):
                prev = None
                continue
        except (ValueError, ZeroDivisionError):
            prev = None
            continue
        if v == 0:
            out.append(z)
        elif prev is not None and prev[1] * v < 0:
            try:
                r = mp.findroot(g, (prev[0], z), solver='bisect')
                if abs(g(r)) < 1e-10:
                    out.append(r)
            except Exception:
                pass
        prev = (z, v)
    return out


def reference(job):
    problem, right, miss = job
    try:
        bad = compare(problem, right, None)
        if bad:
            return 'RIGHT ANSWER DIFFERS', problem, str(bad[:2])
        if not compare(problem, right, miss):
            return 'NEAR MISS DOES NOT DIFFER', problem, miss
        return 'ok', problem, ''
    except Exception as e:
        return 'LOOK', problem, '%s: %s' % (type(e).__name__, e)


def given(p, text):
    """The answer text in the problem's own letters."""
    sys.path.insert(0, str(HERE.parent))
    e = expr(text)
    syms = {}
    for v in list(p.data.values()) + list(p.letters or []):
        if isinstance(v, sp.Basic):
            syms.update({s.name: s for s in v.free_symbols})
    return e.xreplace({s: syms[s.name] for s in e.free_symbols if s.name in syms})


def checked(p, value):
    from gr.problem import TYPES, Answer
    c = TYPES[p.type].checker(p)
    v = c.check(Answer(value, 'test', []))
    if v.level == 'yes':
        v = c.confirm(v)
    return v


def one(job):
    sys.path.insert(0, str(HERE.parent))
    from gr.reader import read
    from gr.topics import solved
    problem, right, miss = job
    out = {'problem': problem}
    t = time.time()
    try:
        p = read(problem)
        v = checked(p, given(p, miss))
        out['miss'] = (v.level, v.reason)
        v = checked(read(problem), given(read(problem), right))
        out['right'] = (v.level, v.reason)
    except Exception as e:
        out['error'] = '%s: %s' % (type(e).__name__, e)
    r = solved(problem)
    out['seconds'] = time.time() - t
    if r.get('state') != 'solved' or r.get('level') not in ('yes', 'twice'):
        out['solver'] = ('missed', '%s %s' % (r.get('state'), r.get('error') or r.get('reason') or r.get('words') or ''))
        return out
    plain = r['plain']
    if r.get('kind') == 'solve' or problem.startswith('solve'):
        plain = 'FiniteSet(%s)' % plain.strip('{}[]') if not plain.startswith('FiniteSet') else plain
    try:
        bad = compare(problem, right, plain)
        lim = bool(r.get('conditions'))
        out['solver'] = ('right' if not bad else 'limited' if lim else 'WRONG', plain + ('   for ' + ', '.join(r['conditions']) if lim else ''), r.get('level'))
    except Exception as e:
        out['solver'] = ('LOOK', '%s (%s: %s)' % (plain, type(e).__name__, e), r.get('level'))
    return out


def run(which):
    with ProcessPoolExecutor(3) as pool:
        got = list(pool.map(one, lines(which)))
    through = refused = 0
    for o in got:
        m, r, s = o.get('miss', ('?', '')), o.get('right', ('?', '')), o.get('solver', ('?', ''))
        through += m[0] in ('yes', 'twice')
        refused += r[0] not in ('yes', 'twice')
        flag = 'LET THROUGH' if m[0] in ('yes', 'twice') else 'refused'
        print('%-11s right:%-6s solver:%-7s %5.1fs  %s' % (flag, r[0], s[0], o.get('seconds', 0), o['problem']))
        if m[0] in ('yes', 'twice') or r[0] not in ('yes', 'twice') or s[0] not in ('right',) or 'error' in o:
            print('            miss %s | right %s | solver %s %s' % (m, r, s[1:], o.get('error', '')))
    c = lambda h: sum(o.get('solver', ('',))[0] == h for o in got)
    print('%d problems: near misses let through %d; right answers not accepted %d; solver right %d, limited %d, wrong %d, missed %d, to look at %d' % (
        len(got), through, refused, c('right'), c('limited'), c('WRONG'), c('missed'), c('LOOK')))


if __name__ == '__main__':
    if sys.argv[1:] and sys.argv[1] in ('dev', 'final'):
        run(sys.argv[1])
        sys.exit()
    with ProcessPoolExecutor(4) as pool:
        got = list(pool.map(reference, lines()))
    for how, problem, more in got:
        if how != 'ok':
            print(how, ' ', problem, ' ', more[:300])
    print(sum(g[0] == 'ok' for g in got), 'of', len(got), 'references agree, with a near miss that differs')
    sys.exit(any(g[0] != 'ok' for g in got))
