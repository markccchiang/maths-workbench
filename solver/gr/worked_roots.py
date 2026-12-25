"""Worked steps for equations with more than a list of plain solutions: trigonometric equations, Lambert's W, numbers."""
import mpmath as mp
import sympy as sp

from . import roots, trig
from .worked import L, node

T_, n_ = sp.Symbol('t'), sp.Symbol('n', integer=True)


def line(a, T, n=n_):
    """a + n T, the fixed part first."""
    step = L(T * n)
    if a == 0:
        return step
    return '%s%s%s' % (L(a), ' - ' if step.startswith('-') else ' + ', step.lstrip('- '))


def apart(e, n):
    """(a, T) of a + n T."""
    e = sp.expand(e)
    return e.subs(n, 0), sp.simplify(e.coeff(n))


def same_sets(mine, theirs, letters):
    """Do two lists of solutions, with or without a whole number n, hold the same?"""
    env = {s: mp.mpf(7 + 3 * i) / 5 for i, s in enumerate(sorted(letters, key=str))}
    if len(mine) != len(theirs):
        return False
    A, B = ([roots.Line(e, env, letters) for e in S] for S in (mine, theirs))
    if any(q.curved for q in A + B):
        first = lambda q: [q.at(k0 + s * j) for k0, s in q.runs for j in (0, 1, 5)] if q.n else [q.a]
        return all(any(all(b.near(z, mp.mpf('1e-15') * (1 + abs(z))) for z in first(a)) for b in B) for a in A) and all(any(all(a.near(z, mp.mpf('1e-15') * (1 + abs(z))) for z in first(b)) for a in A) for b in B)
    return all(any(bool(a.b) == bool(b.b) and bool(a.n and a.n.is_nonzero) == bool(b.n and b.n.is_nonzero) and b.has(a.at(1) if a.n else a.a) and (not a.b or abs(abs(a.b) - abs(b.b)) < mp.mpf('1e-12')) for b in B) for a in A)


def trig_steps(f, x, n):
    r = trig.solve(f, x, n)
    if not r['solutions']:
        return None
    t, P, den = r['angle'], r['polynomial'], r['denominator']
    u = x if t == x else T_
    S, C = trig.S, trig.C
    show = lambda e: L(e.subs({S: sp.sin(u), C: sp.cos(u)}))
    ns = []
    if 'turned' in r:
        ns.append(node('Turn the products into sums: $%s = 0$' % L(r['turned'])))
    if u != x:
        ns.append(node('Put $t = %s$' % L(t)))
    F = sp.prod([q[1] for q in r['parts']])
    used = [k for k, on in (('multiple angles are written with $\\sin %s$ and $\\cos %s$' % (L(u), L(u)), len({q.args[0] for q in f.atoms(*trig.TRIG)}) > 1),
                            ('$\\sin^2 %s + \\cos^2 %s = 1$ removes one of the two' % (L(u), L(u)), any(q[0] != 'both' for q in r['parts']) and P.has(S) and P.has(C)),
                            ('$\\tan$, $\\cot$, $\\sec$ and $\\csc$ are fractions of them', f.has(sp.tan, sp.cot, sp.sec, sp.csc) and den != 1)) if on]
    if den != 1:
        ns.append(node('With sines and cosines, over one denominator, the numerator must be zero and the denominator $%s$ must not: $%s = 0$' % (show(den), show(sp.factor(P)))))
    elif used:
        ns.append(node('Rewrite the equation%s: $%s = 0$' % (' (' + '; '.join(used) + ')' if used else '', show(F))))
    many = len(r['parts']) > 1
    if many and den == 1 and not used:
        ns.append(node('Factor: $%s = 0$' % show(F)))
    if many:
        ns.append(node('A product is zero when one of its factors is zero'))
    for kind, h, vals, here in r['parts']:
        sub = []
        if kind == 'both':
            a, b, c = h.coeff(S), h.coeff(C), h.subs({S: 0, C: 0})
            if c == 0:
                sub.append(node('Divide by $\\cos %s$, which is not zero here: $\\tan %s = %s$' % (L(u), L(u), L(vals[0]))))
            else:
                R = sp.sqrt(a**2 + b**2)
                phi = sp.simplify(sp.atan(b / a) + (0 if a > 0 else sp.pi))
                sub.append(node('Write the two as one sine, with $R = \\sqrt{%s} = %s$ and $\\varphi = %s$: $%s\\,\\sin\\left(%s + \\varphi\\right) = %s$' % (
                    L(sp.UnevaluatedExpr(a)**2) + ' + ' + L(sp.UnevaluatedExpr(b)**2), L(R), L(phi), '' if R == 1 else L(R), L(u), L(-c))))
                sub.append(node('So $\\sin\\left(%s + \\varphi\\right) = %s$' % (L(u), L(vals[0]))))
            name = None
        else:
            name = '\\cos' if kind == 'cos' else '\\sin'
        if name:
            for v in vals:
                got = trig.base(kind, v)
                if not got:
                    sub.append(node('$%s %s = %s$ has no real solution, because the value lies outside $[-1, 1]$' % (name, L(u), L(v))))
                else:
                    sub.append(node('$%s %s = %s$ gives $%s$' % (name, L(u), L(v), ',\\ '.join('%s = %s' % (L(u), line(trig.tidy_angle(a, T), T, n)) for a, T in got))))
        else:
            sub.append(node('This gives $%s$' % ',\\ '.join('%s = %s' % (L(u), line(trig.tidy_angle(a, T), T, n)) for a, T in here)))
        if many or sub and len(vals) > 1:
            ns.append(node('$%s = 0$' % show(sp.factor(h)), sub))
        else:
            ns += sub
    tail = []
    if r['dropped']:
        tail.append('leaving out those that make the denominator zero')
    if len(r['families']) < sum(len(q[3]) for q in r['parts']):
        tail.append('with repeated solutions written once')
    if not tail and u == x and not many and len(vals) == 1:
        ns[-1]['t'] += ', where $%s$ is any whole number' % L(n)
        return ns, r['solutions']
    ns.append(node('All the solutions%s: $%s$, where $%s$ is any whole number' % (
        ', ' + ', '.join(tail) if tail else '', ',\\ '.join('%s = %s' % (L(x), line(*apart(s, n), n)) for s in r['solutions']), L(n))))
    return ns, r['solutions']


def inside_steps(f, x, n):
    """cos(1/x) = 0: solve for u = 1/x first, then undo it."""
    from . import inside
    from .types.everyday import written
    r = inside.solve(f, x, n)
    g, u = r['g'], inside.U
    sub = trig_steps(r['inner'], u, n)
    if not sub:
        return None
    ns = [node('The unknown appears only inside $%s$. Put $u = %s$ and solve $%s = 0$' % (L(g), L(g), L(r['inner'])), sub[0])]
    say = {'nonzero': 'never $0$', 'nonneg': 'never negative', 'pos': 'always positive'}.get(r['values'])
    out = ',\\ '.join('u = %s\\ (%s = %s)' % (line(a, b, m), L(m), inside.RANGE[inside.kind_of(m)]) for a, b, m in r['families'])
    ns.append(node('$%s$ is %s, so only these values count: $%s$' % (L(g), say, out) if say else 'Every value of $u$ is possible: $%s$' % out))
    ns.append(node('Solve $u = %s$ for $%s$: $%s$' % (L(g), L(x), ',\\ '.join('%s = %s' % (L(x), L(b)) for b in r['back']))))
    ns.append(node('So $%s$' % ',\\ '.join('%s = %s' % (L(x), written(s, roots.counter(s, {x}))) for s in r['solutions'])))
    return ns, r['solutions']


def fraction_steps(f, x, theirs, n):
    """A fraction: the top is zero and the bottom is not."""
    from . import inside
    from .types.everyday import written
    num, den = sp.fraction(sp.together(f))
    if not den.has(x) or not den.is_polynomial(x):
        return None
    places, r = inside.holes(f, (), x), None
    for way in (lambda: trig_steps(num, x, n), lambda: inside_steps(num, x, n), lambda: product_steps(num, x, theirs, n)):
        try:
            r = r or way()
        except trig.NotThisKind:
            continue
    if not r:
        return None
    keep = inside.without(r[1], places, {x})
    ns = [node('A fraction is zero when its top is zero and its bottom is not. The top: $%s = 0$' % L(num), r[0])]
    ns.append(node('The bottom $%s$ is zero at $%s$. %s' % (L(den), ',\\ '.join('%s = %s' % (L(x), L(z)) for z in places), 'None of the solutions is there' if keep == r[1] else
              'Leave that out: $%s$' % ',\\ '.join('%s = %s%s' % (L(x), written(s, m), '\\ (%s = %s)' % (L(m), inside.RANGE[inside.kind_of(m)]) if m is not None else '') for s in keep for m in [roots.counter(s, {x})]))))
    return ns, keep


def lambert_steps(f, x):
    w = roots.lambert(f, x)
    if not w:
        return None
    ns = []
    if sp.simplify(w['shape'] - f) != 0:
        ns.append(node('Write the equation as $%s = 0$' % L(w['shape'])))
    s, z, a = w['s'], w['z'], w['first']
    u = sp.expand(-s * (x - a))
    ns.append(node('Put $u = %s$. Then the equation is $u\\,e^{u} = %s$' % (L(u), L(z))))
    v = sp.N(z, 20)
    out = [a - sp.LambertW(z) / s]
    if not v.is_real or v < -1 / sp.E.evalf(20):
        return None
    if v < 0:
        out.append(a - sp.LambertW(z, -1) / s)
        ns.append(node('Lambert\'s function $W$ undoes $u\\,e^{u}$. For $-\\frac{1}{e} < %s < 0$ there are two real values, $u = W(%s)$ and $u = W_{-1}(%s)$' % (L(z), L(z), L(z))))
    else:
        ns.append(node('Lambert\'s function $W$ undoes $u\\,e^{u}$, and for a positive number there is one real value: $u = W(%s)$' % L(z)))
    ns.append(node('Solve for $%s$: $%s$' % (L(x), ',\\ '.join('%s = %s \\approx %s' % (L(x), L(sp.simplify(e)), mp.nstr(mp.mpf(str(sp.N(e, 20))), 7)) for e in out))))
    return ns, [sp.simplify(e) for e in out]


def power_steps(f, x):
    """c x^m = r e^(s x): take the m-th root, then Lambert's W."""
    g = sp.expand(f, power_exp=True)
    ex = [t for t in g.atoms(sp.exp, sp.Pow) if t.as_base_exp()[1].has(x) and not t.as_base_exp()[0].has(x)]
    if len(ex) != 1:
        return None
    r = -g.coeff(ex[0])
    rest = sp.factor(sp.expand(g + r * ex[0]))
    c, w = rest.as_independent(x, as_Add=False)
    b, k = ex[0].as_base_exp()
    if not (w.is_Pow and w.base == x and w.exp.is_Integer and w.exp > 1) or r.has(x) or k != x * k.coeff(x):
        return None
    m, q = int(w.exp), r / c
    if not q.is_positive and m % 2 == 0:
        return None
    root = (q**sp.Rational(1, m) if q.is_positive else -(-q)**sp.Rational(1, m)) * b**(k / m)
    ns, out = [], []
    for e in (root, -root) if m % 2 == 0 else (root,):
        got = lambert_steps(x - e, x)
        ns.append(node('$%s = %s$' % (L(x), L(e)), got[0] if got else [node('has no real solution, because $u\\,e^{u}$ is never below $-\\frac{1}{e}$')]))
        out += got[1] if got else []
    return [node('Take the root of $%s = %s$%s' % (L(w), L(q * ex[0]), ', with both signs' if m % 2 == 0 else ''), ns)], out


def abs_steps(f, x):
    """Absolute values of linear functions: one case between each two points where an inside is zero."""
    from .worked import equation
    A = [t for t in f.atoms(sp.Abs) if t.has(x)]
    if not A or any(sp.diff(t.args[0], x, 2) != 0 or sp.diff(t.args[0], x).has(x) for t in A) or f.free_symbols != {x}:
        return None
    cut = sorted({sp.simplify(-t.args[0].subs(x, 0) / sp.diff(t.args[0], x)) for t in A})
    ends = [-sp.oo] + cut + [sp.oo]
    ns, out = [], []
    for a, b in zip(ends, ends[1:]):
        mid = b - 1 if a == -sp.oo else a + 1 if b == sp.oo else (a + b) / 2
        g = sp.expand(f.subs({t: t.args[0] if t.args[0].subs(x, mid) > 0 else -t.args[0] for t in A}))
        case = '%s < %s' % (L(x), L(b)) if a == -sp.oo else '%s \\ge %s' % (L(x), L(a)) if b == sp.oo else '%s \\le %s < %s' % (L(a), L(x), L(b))
        if not g.has(x):
            if g == 0:
                return None
            ns.append(node('For $%s$ the equation is $%s = 0$, which is never true' % (case, L(g))))
            continue
        r = equation(g, x)
        if not r:
            return None
        sub = list(r[0])
        for z in r[1]:
            if not z.is_real:
                continue
            fits = (a == -sp.oo or z >= a) and (b == sp.oo or z < b)
            sub.append(node('$%s = %s$ %s' % (L(x), L(z), 'lies in this range' if fits else 'does not lie in this range, so it is left out')))
            if fits:
                out.append(z)
        ns.append(node('For $%s$ the equation is $%s = 0$' % (case, L(g)), sub))
    return [node('The insides of the absolute values change sign at $%s$. Between these points each $|u|$ is $u$ or $-u$' % ',\\ '.join('%s = %s' % (L(x), L(c)) for c in cut), ns)], out


def tested(f, x, vals, why):
    """The candidates that really solve f = 0, with a line for each."""
    rows, keep = [], []
    for z in vals:
        if not z.is_real:
            continue
        v = sp.simplify(f.subs(x, z))
        ok = v == 0 or v.is_number and not v.has(sp.nan, sp.zoo) and abs(sp.N(v, 25)) < 1e-18
        rows.append(node('$%s = %s$ %s' % (L(x), L(z), 'satisfies the equation' if ok else 'does not satisfy it, so it is left out')))
        if ok:
            keep.append(z)
    return [node(why, rows)], keep


def log_steps(f, x):
    """Several logarithms put together, and x ln x = c."""
    from .worked import equation
    g = sp.expand(sp.numer(sp.together(f)))
    a, b = g.coeff(x * sp.log(x)), g.subs(sp.log(x), 0)
    if a != 0 and not b.has(x) and sp.expand(g - a * x * sp.log(x) - b) == 0:
        z = sp.simplify(-b / a)
        ns = [node('Multiply by $%s$: $%s = 0$' % (L(x), L(g)))] if sp.expand(g - f) != 0 else []
        ns.append(node('So $%s \\ln %s = %s$. Put $t = \\ln %s$, so $%s = e^{t}$: $t\\,e^{t} = %s$' % (L(x), L(x), L(z), L(x), L(x), L(z))))
        v = sp.N(z, 20)
        if v < -1 / sp.E.evalf(20):
            return None
        out = [sp.exp(sp.LambertW(z))] + ([sp.exp(sp.LambertW(z, -1))] if v < 0 else [])
        ns.append(node('Lambert\'s function $W$ undoes $t\\,e^{t}$: $t = W(%s)$%s, so $%s$' % (
            L(z), ' or $t = W_{-1}(%s)$' % L(z) if v < 0 else '', ',\\ '.join('%s = %s \\approx %s' % (L(x), L(e), mp.nstr(mp.mpf(str(sp.N(e, 20))), 7)) for e in out))))
        return ns, out
    g = sp.expand(f)
    logs = [t for t in g.atoms(sp.log) if t.has(x)]
    if len(logs) < 2:
        return None
    c = [g.coeff(t) for t in logs]
    rest = sp.expand(g - sum(q * t for q, t in zip(c, logs)))
    if rest.has(x) or not all(q.is_Integer for q in c):
        return None
    u, v = sp.prod([t.args[0]**q for q, t in zip(c, logs)]), sp.simplify(sp.exp(-rest))
    r = equation(u - v, x)
    if not r:
        return None
    more, keep = tested(f, x, r[1], 'Putting logarithms together can add solutions, so put each back')
    return [node('Put the logarithms together, $\\ln u + \\ln v = \\ln(uv)$: $\\ln\\left(%s\\right) = %s$' % (L(u), L(-rest))), node('Raise $e$ to both sides: $%s = %s$' % (L(u), L(v)), r[0])] + more, keep


def one_abs_steps(f, x):
    """|u| = k."""
    from .worked import equation
    A = [t for t in f.atoms(sp.Abs) if t.has(x)]
    if len(A) != 1:
        return None
    c = sp.expand(f).coeff(A[0])
    rest = sp.expand(f - c * A[0])
    if c.has(x) or rest.has(x) or c == 0:
        return None
    k, u = sp.simplify(-rest / c), A[0].args[0]
    if not k.is_nonnegative:
        return None
    ns, out = [], []
    for z in (k, -k) if k != 0 else (k,):
        r = equation(u - z, x)
        if not r:
            return None
        ns.append(node('$%s = %s$' % (L(u), L(z)), r[0]))
        out += [s for s in r[1] if s.is_real and s not in out]
    return [node('$%s = %s$ means that $%s$ is $%s$%s' % (L(A[0]), L(k), L(u), L(k), ' or $%s$' % L(-k) if k != 0 else ''), ns)], out


def two_root_steps(f, x):
    """p sqrt(u) + q sqrt(v) = c, squared twice."""
    from .worked import equation
    g = sp.expand(f)
    R = sorted((t for t in g.atoms(sp.Pow) if t.has(x) and t.exp == sp.S.Half), key=sp.default_sort_key)
    if len(R) != 2:
        return None
    p, q = (g.coeff(t) for t in R)
    c = sp.expand(-(g - p * R[0] - q * R[1]))
    if any(t.has(x) for t in (p, q, c)) or p == 0 or q == 0:
        return None
    left, right = p * R[0], c - q * R[1]
    L2, R2 = sp.expand(left**2), sp.expand(right**2)
    alone = -2 * c * q * R[1]
    rest = sp.expand(L2 - (R2 - alone))
    if alone == 0:
        return None
    h = sp.expand(rest**2 - sp.expand(alone**2))
    r = equation(h, x)
    if not r:
        return None
    more, keep = tested(f, x, r[1], 'Squaring can add solutions, so put each back into the equation')
    return [node('Put one root on each side: $%s = %s$' % (L(left), L(right))),
            node('Square both sides and leave the remaining root alone: $%s = %s$' % (L(rest), L(alone))),
            node('Square again: $%s = 0$' % L(h), r[0])] + more, keep


def number_steps(f, x, theirs):
    """Roots found by changes of sign. Only for solutions without a whole number n."""
    R = roots.scan(f, x)
    if not R:
        return None
    if max(abs(r) for r, _ in R) > 45:                           # without end: those that the answer lists
        top = max(abs(roots.Line(t, {}, ()).a) for t in theirs) + mp.mpf('1e-6')
        R = [(r, t) for r, t in R if abs(r) <= top]
    low = min(abs(roots.Line(t, {}, ()).a) for t in theirs)
    if len(R) > 20 and low > 0:                                  # crowding towards 0
        R = sorted((mp.re(roots.Line(t, {}, ()).a), False) for t in theirs)
    if len(R) > 20:
        return None
    rows = []
    for r, touch in R:
        hit = next((t for t in theirs if roots.Line(t, {}, ()).has(r, touch)), None)
        if hit is None:
            return None
        if not hit.has(sp.Float):
            rows.append(node('$%s = %s$: putting it into the equation shows that it is exact' % (L(x), L(hit))))
            continue
        a, b = sp.floor(sp.Float(str(r)) * 10) / 10, sp.ceiling(sp.Float(str(r)) * 10) / 10
        u, v = (sp.N(f.subs(x, q), 12) for q in (a, b))
        if touch or not (u.is_real and v.is_real and u * v < 0):
            rows.append(node('$%s \\approx %s$' % (L(x), mp.nstr(r, 12))))
        else:
            rows.append(node('$f(%s) \\approx %s$ and $f(%s) \\approx %s$ have different signs, so there is a solution between them. Halving the interval again and again gives $%s \\approx %s$' % (
                mp.nstr(mp.mpf(str(a)), 6), mp.nstr(mp.mpf(str(u)), 4), mp.nstr(mp.mpf(str(b)), 6), mp.nstr(mp.mpf(str(v)), 4), L(x), mp.nstr(r, 12))))
    if not any(t.has(sp.Float) for t in theirs):
        return None
    return [node('No formula was found, so look for changes of sign of $f(%s) = %s$' % (L(x), L(f)), rows)], theirs


def polynomial_steps(f, x, theirs):
    """A polynomial with a factor that has no formula for its roots."""
    if not f.is_polynomial(x) or not any(t.has(sp.Float) for t in theirs):
        return None
    from .worked import equation, roots_text
    r = roots.polynomial(f, x)
    if r is None:
        return None
    ns, F = [], sp.factor_list(f, x)[1]
    if len(F) > 1:
        ns.append(node('Factor: $%s = %s$. A product is zero when one of its factors is zero' % (L(f), L(sp.factor(f)))))
    for g, _ in F:
        got = equation(g, x)
        if got and not any(z.has(sp.CRootOf) for z in got[1]):
            ns.append(node('$%s = 0$ gives $%s$' % (L(g), roots_text(x, got[1])), got[0]))
            continue
        near = sorted((sp.N(z, 12) for z in sp.Poly(g, x).nroots(n=20, maxsteps=200)), key=lambda z: (sp.im(z) != 0, sp.re(z)))
        ns.append(node('$%s$ has degree $%d$ and does not factor further, and no formula was found for its roots. It has exactly $%d$ of them, complex ones included; calculated with numbers they are $%s$' % (
            L(g), sp.degree(g, x), sp.degree(g, x), ',\\ '.join(L(z) for z in near))))
    return ns, list(r[0].args)


def product_steps(f, x, theirs, n):
    """A product such as x sin x: every factor on its own."""
    from .worked import equation, roots_text
    parts = [q for q in sp.Mul.make_args(sp.factor(f)) if q.has(x)]
    if len(parts) < 2 or any(q.is_Pow and q.exp.is_negative for q in parts):
        return None
    rows, mine = [], []
    for q in parts:
        q = q.base if q.is_Pow and q.exp.is_number else q
        try:
            r = trig_steps(q, x, n)
        except trig.NotThisKind:
            r = equation(q, x)
        if not r:
            return None
        rows.append(node('$%s = 0$ gives $%s$' % (L(q), ',\\ '.join('%s = %s' % (L(x), line(*apart(s, n), n) if sp.sympify(s).has(n) else L(s)) for s in r[1])), r[0]))
        mine += [s for s in r[1] if s not in mine]
    whole = [s for s in mine if sp.sympify(s).has(n)]
    once = [s for s in mine if s in whole or not any(roots.Line(w, {}, ()).has(roots.Line(s, {}, ()).a) for w in whole)]
    ns = [node('A product is zero when one of its factors is zero: $%s = 0$' % L(sp.factor(f)), rows)]
    none = [s for s in once if s not in whole and f.subs(x, s).has(sp.nan, sp.zoo, sp.oo)]
    if none:
        ns.append(node('Leave out $%s$: the equation has no value there' % ',\\ '.join('%s = %s' % (L(x), L(s)) for s in none)))
        once = [s for s in once if s not in none]
        mine = [s for s in mine if s not in none]
    if len(once) < len(mine):
        ns.append(node('$%s$ is already among the others' % ',\\ '.join('%s = %s' % (L(x), L(s)) for s in mine if s not in once)))
    return ns, once


def steps(f, x, theirs, letters):
    """(nodes) that reach the same solutions, or None."""
    parts = sp.Mul.make_args(sp.factor(f))
    never = [q for q in parts if isinstance(q, sp.exp)]
    if never and len(parts) > len(never):
        rest = sp.Mul(*[q for q in parts if q not in never])
        inner = steps(rest, x, theirs, letters) if rest.has(x) else None
        return inner and [node('$%s$ is never zero, so divide by it: $%s = 0$' % (L(sp.Mul(*never)), L(rest)))] + inner
    known = set(letters) | {x}
    n = next((c for c in (roots.counter(t, known) for t in theirs) if c is not None), None)
    N = n if n is not None and not n.is_nonzero and not n.is_nonnegative else sp.Symbol(n.name, integer=True) if n is not None else n_
    for way in (lambda: trig_steps(f, x, N), lambda: None if letters else product_steps(f, x, theirs, N), lambda: inside_steps(f, x, N), lambda: fraction_steps(f, x, theirs, N), lambda: lambert_steps(f, x), lambda: power_steps(f, x), lambda: one_abs_steps(f, x), lambda: abs_steps(f, x), lambda: log_steps(f, x), lambda: two_root_steps(f, x), lambda: polynomial_steps(f, x, theirs), lambda: number_steps(f, x, theirs)):
        try:
            r = way()
        except (trig.NotThisKind, TypeError, ValueError, NotImplementedError, sp.PolynomialError):
            continue
        if r and same_sets(r[1], theirs, letters):
            return r[0]
    return None
