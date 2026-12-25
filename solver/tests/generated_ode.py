"""Make 100 initial-value problems with known solutions (50 dev, 50 final):   generated_ode.py

A solution y is picked from simple pieces, an operator L is picked, and the equation is L[y] = L[y_true] with
initial conditions taken from y_true. The reference is y_true at a point a little past the initial point.
Writes data/generated-ode.json (made up here)."""
import json
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sympy as sp
from gr.paths import DATA

x = sp.Symbol('x')


def piece(rng):
    a, b = rng.choice([1, 2, 3, -1, -2, sp.Rational(1, 2)]), rng.choice([1, 2, 3])
    return rng.choice([sp.exp(a * x), sp.sin(b * x), sp.cos(b * x), x**rng.randint(1, 3), x * sp.exp(a * x), sp.exp(a * x) * sp.sin(b * x),
                       sp.Integer(rng.randint(1, 5)), 1 / (1 + x), sp.log(1 + x)])


def one(rng):
    n = rng.choice([1, 1, 2, 2, 2, 3])
    y = sum(rng.choice([1, 2, -1, 3]) * piece(rng) for _ in range(rng.randint(1, 2)))
    if rng.random() < .7:
        c = [rng.randint(-4, 4) for _ in range(n)] + [1]
    else:
        c = [rng.choice([1, x, x**2, 1 + x, rng.randint(-3, 3)]) for _ in range(n)] + [rng.choice([1, 1, x, 1 + x**2])]
    if c[n] == 0:
        return None
    L = sum(ck * y.diff(x, k) for k, ck in enumerate(c))
    g = sp.simplify(L)
    Y = ["y", "y'", "y''", "y'''"]
    lhs = ' + '.join('(%s)*%s' % (ck, Y[k]) for k, ck in enumerate(c) if ck != 0)
    x0 = 0
    ics = []
    for k in range(n):
        v = y.diff(x, k).subs(x, x0)
        if not v.is_finite:
            return None
        ics.append("%s(%s)=%s" % (Y[k], x0, sp.sstr(v)))
    text = 'dsolve(%s = %s, y(x), %s)' % (lhs, sp.sstr(g), ', '.join(ics))
    return dict(text=text, at='1/2', value=str(sp.N(y.subs(x, sp.Rational(1, 2)), 20)), entry='', how=['order %d' % n])


def main():
    rng = random.Random(2026)
    out = []
    while len(out) < 100:
        r = one(rng)
        if r and r['text'] not in {o['text'] for o in out}:
            r['set'] = 'dev' if len(out) % 2 == 0 else 'final'
            out.append(r)
    (DATA / 'generated-ode.json').write_text(json.dumps(out, indent=1))
    print(len(out), 'problems')


if __name__ == '__main__':
    main()
