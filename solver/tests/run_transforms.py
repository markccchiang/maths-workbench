"""The problems of tests/outside-transform-pages.txt.

    run_transforms.py --references     compares each reference with the defining integral, calculated with mpmath alone, without the solver;
                                       for ilaplace the Laplace transform of the reference is compared with the given function
    run_transforms.py dev|final        what the solver makes of them: an answer is right when it passes the solver's check and agrees
                                       with the reference at the same places"""
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mpmath as mp
HERE = Path(__file__).resolve().parent


def lines(which=None):
    L = [l.split(None, 1) for l in (HERE / 'outside-transform-pages.txt').read_text(encoding='utf-8').splitlines() if l and l[0] != '#']
    return [tuple(t.strip().split(' => ')) for half, t in L if which in (None, half)]


def take(text):
    """(kind, function, variable, new variable, conditions)"""
    body, _, when = text.partition(' for ')
    m = re.fullmatch(r'(\w+)\((.*), (\w), (\w)\)', body)
    return m[1], m[2], m[3], m[4], when


NAMES = dict(exp=mp.exp, sin=mp.sin, cos=mp.cos, sqrt=mp.sqrt, sinh=mp.sinh, cosh=mp.cosh, coth=mp.coth, atan=mp.atan, ln=mp.log,
             gamma=mp.gamma, zeta=mp.zeta, pi=mp.pi, I=mp.j, abs=abs, sign=mp.sign, floor=mp.floor, max=lambda a, b: mp.mpf(max(a, b)),
             heaviside=lambda z: mp.mpf(1) if z > 0 else mp.mpf(0))


def function(text, var):
    code = compile(text.replace('^', '**'), 'f', 'eval')
    return lambda v: eval(code, {'__builtins__': {}}, {**NAMES, var: v})


def places(kind, when):
    """Values of s or k where the transform is compared: inside the conditions."""
    if kind == 'mellin':
        lo = {'0<s<4': ('.7', '1.9', '3.1'), '-1<s<0': ('-.3', '-.55', '-.8'), 's>0': ('.8', '1.6', '2.5'), 's>1': ('1.6', '2.4', '3.3')}[when]
        return [mp.mpf(q) for q in lo]
    if kind in ('laplace', 'ilaplace'):
        return [mp.mpf(q) for q in (('2.6', '3.3', '4.1') if when else ('1.3', '2.2', '3.7'))]
    return [mp.mpf(q) for q in ('.5', '1.5', '2.3', '-.7')] if kind == 'fourier' else [mp.mpf(q) for q in ('.5', '1.5', '2.3')]


def laplace(f, s, kinks):
    """Integral of f(t) e^(-s t) over (0, oo), cut at the kinks of f and summed to 600, where the rest is below e^(-100) even for f ~ e^t and s = 1.3."""
    cuts = sorted({mp.mpf(0)} | {q for q in kinks if 0 < q < 90} | {mp.mpf(q) for q in (90, 150, 250, 400, 600)})
    return mp.quad(lambda t: f(t) * mp.exp(-s * t), cuts)


def kinks_of(text):
    out = {mp.mpf(q) for q in range(-3, 91)} if 'floor' in text else {mp.mpf(q) for q in (-2, -1, 0, 1, 2, 3)}
    if 'abs(sin' in text:
        out |= {k * mp.pi for k in range(0, 29)}
    return out


def oscillating(g, k):
    """Integral of g over (0, oo) where g decays slowly and oscillates with frequency k (or 1 and k together)."""
    return mp.quadosc(g, [0, mp.inf], omega=abs(k) if abs(k) > .2 else 1)


def defining(kind, f, k, text):
    """The transform at k, from its definition."""
    K = kinks_of(text)
    if kind == 'laplace':
        return laplace(f, k, K)
    if kind == 'mellin':
        if abs(f(mp.mpf(60))) < mp.mpf(10)**-12:
            return mp.quad(lambda x: f(x) * x**(k - 1), [0, 1, mp.inf])
        # a slow tail, as ln(1 + x): beyond 1 with x = e^u, where the integrand decays exponentially in u
        return mp.quad(lambda x: f(x) * x**(k - 1), [0, 1]) + mp.quad(lambda u: f(mp.exp(u)) * mp.exp(k * u), [0, 5, 20, mp.inf])
    slow = abs(f(mp.mpf(60))) > mp.mpf(10)**-12
    if kind in ('fouriersin', 'fouriercos'):
        w = mp.sin if kind == 'fouriersin' else mp.cos
        g = lambda x: f(x) * w(k * x)
        v = oscillating(g, k) if slow else mp.quad(g, sorted({mp.mpf(0)} | {q for q in K if q > 0} | {mp.inf}))
        return mp.sqrt(2 / mp.pi) * v
    if 'sin(x)/x' in text:                                   # even: 2 times the integral over (0, oo) of sin(x) cos(k x) / x = (sin((1+k) x) + sin((1-k) x)) / (2 x)
        part = lambda a: mp.quadosc(lambda x: mp.sin(a * x) / x, [0, mp.inf], omega=abs(a)) if a else 0
        return (part(1 + k) + part(1 - k)) / mp.sqrt(2 * mp.pi)
    if slow:
        c = oscillating(lambda x: f(x) * mp.cos(k * x), k) + oscillating(lambda x: f(-x) * mp.cos(k * x), k)
        s = oscillating(lambda x: f(x) * mp.sin(k * x), k) - oscillating(lambda x: f(-x) * mp.sin(k * x), k)
    else:
        cuts = sorted({-mp.inf, mp.inf} | K)
        c, s = mp.quad(lambda x: f(x) * mp.cos(k * x), cuts), mp.quad(lambda x: f(x) * mp.sin(k * x), cuts)
    return (c + mp.j * s) / mp.sqrt(2 * mp.pi)


def reference(text, want):
    kind, f, var, new, when = take(text)
    mp.mp.dps = 80 if kind == 'mellin' else 30           # ln(1 + x) near 0 needs the digits: x^(s-1) is large there
    out = []
    for k in places(kind, when):
        if kind == 'ilaplace':                              # the Laplace transform of the reference is the given function
            got, value = laplace(function(want, new), k, kinks_of(want)), function(f, var)(k)
        else:
            got, value = defining(kind, function(f, var), k, text), function(want, new)(k)
        out.append(abs(got - value) / (1 + abs(value)))
    worst = max(out)
    return 'agrees' if worst < mp.mpf(10)**-12 else 'differs by %s' % mp.nstr(worst, 3)


def agrees(text, want, r):
    """The solver's answer and the reference at the same places."""
    import sympy as sp
    kind, f, var, new, when = take(text)
    names = {'exp': sp.exp, 'sin': sp.sin, 'cos': sp.cos, 'sqrt': sp.sqrt, 'sinh': sp.sinh, 'cosh': sp.cosh, 'coth': sp.coth, 'atan': sp.atan,
             'ln': sp.log, 'log': sp.log, 'gamma': sp.gamma, 'zeta': sp.zeta, 'pi': sp.pi, 'I': sp.I, 'E': sp.E, 'sign': sp.sign, 'heaviside': sp.Heaviside,
             'Heaviside': sp.Heaviside, 'floor': sp.floor, 'abs': sp.Abs, 'Abs': sp.Abs, new: sp.Symbol(new)}
    got = sp.sympify(r['plain'].replace('^', '**'), locals=names)
    ref = sp.sympify(want.replace('^', '**'), locals=names)
    for k in places(kind, when):
        a, b = complex(sp.N(got.subs(names[new], sp.Float(str(k), 30)), 25)), complex(sp.N(ref.subs(names[new], sp.Float(str(k), 30)), 25))
        if abs(a - b) > 1e-9 * (1 + abs(b)):
            return False
    return True


def one(job):
    sys.path.insert(0, str(HERE.parent))
    from gr.topics import solved
    text, want = job
    t = time.time()
    r = solved(text)
    took, state = time.time() - t, r.get('state')
    if state != 'solved' or r.get('level') not in ('yes', 'twice'):
        return 'missed', text, '%s %s' % (state, r.get('error') or r.get('reason') or r.get('words') or ''), took, '', 0
    try:
        ok = agrees(text, want, r)
    except Exception as e:
        return 'LOOK', text, '%s (%s)' % (r['plain'], e), took, r['level'], len(r.get('worked') or [])
    return 'right' if ok else 'WRONG', text, r['plain'], took, r['level'], len(r.get('worked') or [])


def run(which):
    with ProcessPoolExecutor(3) as pool:
        got = list(pool.map(one, lines(which)))
    for how, text, out, took, level, n in got:
        print('%-7s %-7s %2d steps %5.1fs  %s\n            %s' % (how, level, n, took, text, out[:200]))
    c = lambda h: sum(q[0] == h for q in got)
    print('%d problems: %d right, %d wrong, %d missed, %d to look at; %d checked twice, %d with steps' % (
        len(got), c('right'), c('WRONG'), c('missed'), c('LOOK'), sum(q[4] == 'twice' for q in got), sum(q[5] > 0 for q in got)))


if __name__ == '__main__':
    if sys.argv[1:] and sys.argv[1] in ('dev', 'final'):
        run(sys.argv[1])
        sys.exit()
    with ProcessPoolExecutor(4) as pool:
        L = lines()
        got = list(zip(pool.map(reference, *zip(*L)), L))
    for r, (t, w) in got:
        if r != 'agrees':
            print(r, ' ', t, '=>', w)
    print(sum(r == 'agrees' for r, _ in got), 'of', len(got), 'references agree')
    sys.exit(any(r != 'agrees' for r, _ in got))
