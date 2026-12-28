"""Worked steps: a route, step by step, to an answer that another engine found and the checks passed.

Every route ends in a value that is compared with the checked answer; a route that does not reach the same value
is dropped, so a step list never contradicts the answer it explains. Steps are nodes {'t': text with $latex$, 's': [nodes]}.
"""
import random
import time

import mpmath as mp
import sympy as sp
from sympy.integrals import manualintegrate as MI

from .clock import TimeUp, limit
from .fns import to_sympy
from . import extras

TEX = dict(ln_notation=True, inv_trig_style='full')
MOST = 40                                   # longer routes are not shown


def L(e):
    return sp.latex(e, **TEX)


def node(t, s=(), cite=None):
    """One step: text, smaller steps, and optionally the standard result it uses, as (problem text, value), for the
    extra engines to say where it can be found (see cite)."""
    n = {'t': t, 's': [z for z in s if z]}
    if cite:
        n['k'] = cite
    return n


def ptext(e):
    """An expression as solver input, for a step's standard result."""
    return sp.sstr(e).replace('**', '^')


def lookup(text, value):
    """Where this standard result can be found, from the extra engines (see gr/extras/), or ''."""
    for h in extras.hooks('cite'):
        try:
            e = h(text, value)
        except (Exception, TimeUp):
            e = ''
        if e:
            return e
    return ''


def cite(ns, seconds=8):
    """Replace each step's standard result ('k') by where it can be found ('e'), where an extra engine knows."""
    todo = []
    def walk(ns):
        for n in ns:
            if 'k' in n:
                todo.append(n)
            walk(n['s'])
    walk(ns)
    try:
        with limit(seconds):
            for n in todo:
                e = lookup(*n['k'])
                if e:
                    n['e'] = e
    except TimeUp:
        pass
    for n in todo:
        n.pop('k', None)
    return ns


def size(ns):
    return sum(1 + size(n['s']) for n in ns)


def same(u, v, letters=(), tries=4, close=1e-8):
    """Equal at several points (letters and variables taken at random positive values)."""
    syms = sorted((sp.sympify(u).free_symbols | sp.sympify(v).free_symbols), key=str)
    rng = random.Random(7)
    good = 0
    for _ in range(tries):
        at = {s: sp.Rational(rng.randint(11, 29), 10) for s in syms}
        try:
            a, b = complex(sp.N(sp.sympify(u).subs(at), 20)), complex(sp.N(sp.sympify(v).subs(at), 20))
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        if not (mp.isfinite(a.real) and mp.isfinite(b.real)):
            continue
        if abs(a - b) > close * max(1, abs(a), abs(b)):
            return False
        good += 1
    return good >= 2


def collected(g, u):
    """Multiply out sums inside g that get shorter: 4u + (u - 2)^2 + 5 is u^2 + 9."""
    def h(e):
        if e.is_Add and e.is_polynomial(u):
            w = sp.expand(e)
            return w if sp.count_ops(w) < sp.count_ops(e) else e
        return e.func(*map(h, e.args)) if e.args and e.has(u) else e
    return h(g)


def level(D, f, x, want=4):
    """Does D stay the same between neighbouring places where f is real? Where f is not, as 1/sqrt(x^2 - 4) for x < 2, |...| has no say."""
    rng, good = random.Random(5), 0
    at = {s: sp.Rational(rng.randint(11, 29), 10) for s in sorted((D.free_symbols | f.free_symbols) - {x}, key=str)}
    for z in (1, 3, 7, 13, 23, 37, 61, 97):
        try:
            y = [complex(sp.N(f.subs(at).subs(x, sp.Rational(q, 10)), 20)) for q in (z, z + 1)]
            d = [complex(sp.N(D.subs(at).subs(x, sp.Rational(q, 10)), 25)) for q in (z, z + 1)]
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        if not all(mp.isfinite(q.real) and abs(q.imag) < 1e-12 for q in y) or not all(mp.isfinite(q.real) for q in d):
            continue
        if abs(d[0] - d[1]) > 1e-9 * max(1, abs(d[0])):
            return False
        good += 1
    return good >= want


# --- integrals

LEAF = {'PowerRule': 'the power rule', 'NestedPowRule': 'the power rule', 'ExpRule': 'the exponential rule',
        'ReciprocalRule': '$\\int \\frac{du}{u} = \\ln|u|$', 'ConstantRule': 'the integral of a constant',
        'SinRule': 'the integral of sine', 'CosRule': 'the integral of cosine', 'SinhRule': 'the integral of sinh', 'CoshRule': 'the integral of cosh',
        'Sec2Rule': '$\\int \\sec^2 u\\,du = \\tan u$', 'Csc2Rule': '$\\int \\csc^2 u\\,du = -\\cot u$',
        'SecTanRule': '$\\int \\sec u \\tan u\\,du = \\sec u$', 'CscCotRule': '$\\int \\csc u \\cot u\\,du = -\\csc u$',
        'ArctanRule': 'the arctangent form', 'ArcsinRule': 'the arcsine form', 'ArcsinhRule': 'the arsinh form',
        'ErfRule': 'the error-function form', 'SqrtQuadraticRule': 'the standard form for $\\int \\sqrt{a + bx + cx^2}\\,dx$',
        'SqrtQuadraticDenomRule': 'the standard form for $\\int \\frac{P(x)}{\\sqrt{a + bx + cx^2}}\\,dx$',
        'ReciprocalSqrtQuadraticRule': 'the standard form for $\\int \\frac{dx}{\\sqrt{a + bx + cx^2}}$',
        'EiRule': 'the exponential integral $\\operatorname{Ei}$', 'SiRule': 'the sine integral $\\operatorname{Si}$',
        'CiRule': 'the cosine integral $\\operatorname{Ci}$', 'ShiRule': 'the hyperbolic sine integral', 'ChiRule': 'the hyperbolic cosine integral',
        'LiRule': 'the logarithmic integral', 'UpperGammaRule': 'the incomplete gamma function', 'FresnelSRule': 'the Fresnel integral $S$',
        'FresnelCRule': 'the Fresnel integral $C$', 'PolylogRule': 'the polylogarithm', 'EllipticFRule': 'the elliptic integral $F$',
        'EllipticERule': 'the elliptic integral $E$'}


def leaf(r, whole):
    return node('Use %s: %s' % (LEAF[type(r).__name__], whole))


def nice(e):
    """The shortest of a few tidy forms."""
    out = [e]
    if sp.count_ops(e) < 80:
        for h in (sp.factor, sp.simplify):
            try:
                out.append(h(e))
            except Exception:
                pass
    return min(out, key=sp.count_ops)


def d_(e, x):
    """e dx, written without a factor 1."""
    return 'd%s' % L(x) if e == 1 else '-d%s' % L(x) if e == -1 else '%s\\,d%s' % ('\\left(%s\\right)' % L(e) if e.is_Add else L(e), L(x))


def ig(f, x):
    return '\\int %s\\,d%s' % (L(f) if not f.is_Add else '\\left(%s\\right)' % L(f), L(x))


LIKE = (MI.ConstantTimesRule, MI.AddRule, MI.URule, MI.PartsRule, MI.CyclicPartsRule, MI.RewriteRule, MI.CompleteSquareRule,
        MI.TrigSubstitutionRule, MI.AlternativeRule, MI.PiecewiseRule)


def parts(r):
    """The rules inside a rule."""
    for k in ('substep', 'v_step', 'second_step'):
        z = getattr(r, k, None)
        if isinstance(z, MI.Rule):
            yield z
    for k in ('substeps', 'parts_rules'):
        for z in getattr(r, k, None) or ():
            if isinstance(z, MI.Rule):
                yield z
    for z in getattr(r, 'subfunctions', None) or ():
        if isinstance(z, tuple) and isinstance(z[0], MI.Rule):
            yield z[0]


def known(r):
    """Every step has a rule; of several alternatives, one is enough."""
    if isinstance(r, MI.DontKnowRule):
        return False
    if isinstance(r, MI.AlternativeRule):
        return any(known(a) for a in r.alternatives)
    return all(known(z) for z in parts(r))


def rename(r, old, new):
    """The same rule with one variable renamed (for a substitution that reuses its variable's name)."""
    import dataclasses
    def conv(v):
        if isinstance(v, MI.Rule):
            return rename(v, old, new)
        if isinstance(v, sp.Basic):
            return v.xreplace({old: new})
        if isinstance(v, (list, tuple)):
            return type(v)(conv(z) for z in v)
        return v
    return dataclasses.replace(r, **{f.name: conv(getattr(r, f.name)) for f in dataclasses.fields(r)})


def unwrap(r):
    """Without case distinctions that have a single case: with positive letters SymPy makes them for cos(a x)."""
    import dataclasses
    def conv(v):
        if isinstance(v, MI.PiecewiseRule) and len(v.subfunctions) == 1 and v.subfunctions[0][1] == True:          # noqa: E712
            return conv(v.subfunctions[0][0])
        if isinstance(v, MI.Rule):
            return dataclasses.replace(v, **{f.name: conv(getattr(v, f.name)) for f in dataclasses.fields(v)})
        if isinstance(v, (list, tuple)) and not isinstance(v, sp.Basic):
            return type(v)(conv(z) for z in v)
        return v
    return conv(r)


class Mismatch(Exception):
    """A step that does not add up: the route is not shown."""


def cst(c):
    """A constant factor written before an integral."""
    return '-' if c == -1 else '\\left(%s\\right)' % L(c) if c.is_Add else L(c)


def say(r, f=None):
    """One rule as a list of nodes. f is the integrand as the step above sees it; every step is checked against it."""
    x, n = r.variable, type(r).__name__
    f = r.integrand if f is None else f
    G = nice(r.eval())
    if not same(sp.diff(G, x), f):
        raise Mismatch
    whole = '$%s = %s$' % (ig(f, x), L(G))
    if isinstance(r, MI.AlternativeRule):
        for alt in sorted((a for a in r.alternatives if known(a)), key=lambda a: sp.count_ops(a.eval())):
            try:
                return say(alt, f)
            except Mismatch:
                pass
        raise Mismatch
    if isinstance(r, MI.ConstantTimesRule):
        c, inner = r.constant, r.substep
        g = sp.simplify(f / c)
        if type(inner).__name__ in LEAF:
            return [node('Take the constant $%s$ outside: %s' % (L(c), whole))]
        return [node('Take the constant $%s$ outside: $%s = %s %s$' % (L(c), ig(f, x), cst(c), ig(g, x)), say(inner, g))]
    if isinstance(r, MI.AddRule):
        gs = [z.integrand for z in r.substeps]
        if not same(sp.Add(*gs), f):
            raise Mismatch
        return [node(('Integrate term by term: $%s = %s$' % (ig(f, x), ' + '.join(ig(g, x) for g in gs))).replace('+ -', '- '),
                     [m for z, g in zip(r.substeps, gs) for m in say(z, g)])]
    if isinstance(r, MI.URule):
        if r.u_func == x and type(r.substep).__name__ in LEAF:
            return [leaf(r.substep, whole)]
        u, du, sub = r.u_var, sp.diff(r.u_func, x), r.substep
        if u == x or u.name == x.name or r.u_func.has(u):          # say it with a new letter
            new = next(sp.Symbol(c) for c in 'wvtsz' if c != x.name)
            sub, u = rename(sub, u, new), new
        g = sub.integrand
        back = g.subs(u, r.u_func) * du
        if not same(back, f):
            c = sp.simplify(f / back)                              # SymPy sometimes leaves a constant out of the record
            if c.has(x) or c.has(u) or c == 0:
                raise Mismatch
            g = c * g
        g = collected(g, u)
        return [node('Substitute $%s = %s$, so $d%s = %s$. The integral becomes $%s$' % (L(u), L(r.u_func), L(u), d_(du, x), ig(g, u)),
                     say(sub, g)), node('Put back $%s = %s$: %s' % (L(u), L(r.u_func), whole))]
    if isinstance(r, MI.PartsRule):
        v, du = r.v_step.eval(), sp.diff(r.u, x)
        g = sp.simplify(v * du)
        u_, w = ('f', 'g') if x.name in ('u', 'v') else ('u', 'v')
        if r.second_step:
            inner = say(r.second_step, g)
            rest = inner if size(inner) > 1 else [node('Then $%s = %s$' % (ig(g, x), L(nice(r.second_step.eval()))))]
        else:
            rest = []
        return [node('Integrate by parts, $\\int %s\\,d%s = %s%s - \\int %s\\,d%s$, with $%s = %s$ and $d%s = %s$, so $d%s = %s$ and $%s = %s$' % (
            u_, w, u_, w, w, u_, u_, L(r.u), w, d_(r.dv, x), u_, d_(du, x), w, L(v)), rest), node('Together: ' + whole)]
    if isinstance(r, MI.CyclicPartsRule):
        return [node('Integrate by parts twice. The first integral comes back, multiplied by $%s$, so move it to the left side and solve: %s' % (L(r.coefficient), whole))]
    if isinstance(r, (MI.CompleteSquareRule, MI.RewriteRule)):
        g = r.rewritten
        if not same(g, f):
            raise Mismatch
        if L(g) == L(f):                                  # nothing to say
            return say(r.substep, g)
        if isinstance(r, MI.CompleteSquareRule):
            word = 'Complete the square'
        elif f.is_rational_function(x) and len(sp.Add.make_args(g)) > 1 and len(sp.Add.make_args(f)) == 1:
            word = 'Split into partial fractions'
        else:
            word = 'Rewrite the integrand'
        return [node('%s: $%s = %s$' % (word, L(f), L(g)), say(r.substep, g))]
    if isinstance(r, MI.TrigSubstitutionRule):
        return [node('Substitute $%s = %s$. The integral becomes $%s$' % (L(x), L(r.func), ig(r.rewritten, r.theta)), say(r.substep, r.rewritten)),
                node('Go back from $%s$ to $%s$: %s' % (L(r.theta), L(x), whole))]
    if isinstance(r, MI.PiecewiseRule):
        return [node('Integrate each piece: ' + whole)]
    if n in LEAF:
        return [leaf(r, whole)]
    raise Mismatch                          # a step with no name explains nothing


def antiderivative(f, x, depth=0):
    from .worked_indefinite import AFTER, BEFORE
    if depth > 2:
        return None, None
    for route in BEFORE:
        r = route(f, x, depth)
        if r:
            return r
    ns, G = first_route(f, x)
    if ns is None and f.has(sp.exp):
        ns, G = by_exp(f, x)
    if ns is None:
        for route in AFTER:
            try:
                r = route(f, x, depth)
            except (ValueError, TypeError, sp.PolynomialError):
                r = None
            if r:
                return r
    return ns, G


def first_route(f, x):
    r = unwrap(MI.integral_steps(f, x))
    if not known(r) and f.has(sp.sinh, sp.cosh, sp.tanh):          # SymPy's rules know exponentials better
        g = sp.expand(f.rewrite(sp.exp))
        ns, G = antiderivative(g, x) if g != f else (None, None)
        if ns is None:
            return None, None
        return [node('Write the hyperbolic functions with exponentials: $%s = %s$' % (L(f), L(g)), ns)], G
    if not known(r):
        return None, None
    G = r.eval()
    if G.has(sp.Integral) or not same(sp.diff(G, x), f):
        return None, None
    try:
        ns = say(r, f)
    except Mismatch:
        return None, None
    return (ns, G) if size(ns) <= MOST else (None, None)


def by_exp(f, x):
    """A rational function of e^x: substitute u = e^x, so dx = du/u."""
    U = sp.Dummy('u', positive=True)
    def swap(t):
        c = sp.simplify(t.args[0] / x)
        return U**c if c.is_Integer else t
    g = f.replace(lambda t: isinstance(t, sp.exp) and t.args[0].has(x), swap)
    if g.has(x) or not g.is_rational_function(U):
        return None, None
    u = sp.Symbol('u')
    h = sp.cancel(g / U).subs(U, u)
    A = sp.apart(h, u)
    rows, H = [], 0
    for t in sp.Add.make_args(A):
        T = sp.integrate(t, u)
        if T.has(sp.Integral):
            return None, None
        rows.append(node('$\\int %s\\,du = %s$' % (L(t), L(T))))
        H += T
    ns = ([node('Split into partial fractions: $%s = %s$' % (L(h), L(A)))] if A != h else []) + \
         ([node('Integrate term by term', rows)] if len(rows) > 1 else rows)
    G = sp.expand_log(H.subs(u, sp.exp(x)), force=True)
    if not same(sp.diff(G, x), f):
        return None, None
    return [node('Substitute $u = e^{%s}$, so $du = e^{%s}\\,d%s$ and $d%s = \\frac{du}{u}$: the integral becomes $\\int %s\\,du$' % (
        L(x), L(x), L(x), L(x), L(h)), ns), node('Put back $u = e^{%s}$: $%s$' % (L(x), L(G)))], G


def integral(p, a):
    if p.type == 'integral':                    # leave time for the routes without an antiderivative
        try:
            with limit(4):
                r = by_antiderivative(p, a)
        except TimeUp:
            r = None
    else:
        r = by_antiderivative(p, a)
    if r is None and p.type == 'integral':
        from .worked_definite import definite_steps
        r = definite_steps(p, a)
    return r


def by_antiderivative(p, a):
    d = p.data
    x, f = d['x'], to_sympy(d['f'])
    ns, G = antiderivative(f, x)
    if ns is None:
        return None
    if p.type == 'indefinite':
        mended = a.value.has(sp.floor) or any('does not jump' in s or 'both sides' in s for s in a.steps)
        leaps = lambda v: any(t.has(sp.tan, sp.cot) for t in v.atoms(sp.atan)) and not v.has(sp.floor)
        mended = mended or leaps(G) and not leaps(a.value)
        if same(G, a.value) and (not mended or G == a.value):
            return ns + [node('Add the constant of integration: $%s = %s + C$' % (ig(f, x), L(a.value)))]
        if not same(sp.diff(G - a.value, x), 0) and not level(G - a.value, f, x):         # differ by a constant (on each interval where both are defined)
            return None
        if mended:
            return ns + [node('This can jump where $%s$ does not. $%s$ differs from it by a constant between the jumps and has none itself, so $%s = %s + C$' % (
                L(f), L(a.value), ig(f, x), L(a.value)))]
        return ns + [node('This differs from $%s$ only by a constant, so $%s = %s + C$' % (L(a.value), ig(f, x), L(a.value)))]
    lo, hi = d['a'], d['b']
    if isinstance(G, sp.Piecewise):                          # x^(1 - p)/(1 - p) for p != 1: the branch for general letters
        ours = [e for e, c in G.args if isinstance(c, sp.Ne) and not c.has(x)]
        if not ours:
            return None
        ns = [{**n, 't': n['t'].replace(L(G), L(ours[0]))} for n in ns]
        G = ours[0]
    beyond = {}                                              # p > 1 is p = 1 + q with q > 0, which a limit can use
    for c in list(p.conditions) + list(a.conditions):
        c = c.reversed if isinstance(c, (sp.StrictLessThan, sp.LessThan)) and c.rhs.is_Symbol else c
        if isinstance(c, (sp.StrictGreaterThan, sp.StrictLessThan)) and c.lhs.is_Symbol and c.lhs != x and c.rhs.is_number and c.rhs != 0 and c.lhs not in beyond:
            q = sp.Dummy('q', positive=True)
            beyond[c.lhs] = c.rhs + q if isinstance(c, sp.StrictGreaterThan) else c.rhs - q

    def toward(e):
        v = sp.limit(G.subs(beyond), x, e, '-' if e == hi else '+')
        for s, w in beyond.items():
            q, = w.free_symbols
            v = v.subs(q, sp.solve(w - s, q)[0])
        return v
    at = lambda e: toward(e) if e in (sp.oo, -sp.oo) or (G.subs(x, e)).has(sp.nan, sp.zoo, sp.oo) or any(q.base == 0 for q in G.subs(x, e).atoms(sp.Pow)) else G.subs(x, e)
    A, B = at(lo), at(hi)
    if A.has(sp.Limit, sp.nan, sp.zoo) or B.has(sp.Limit, sp.nan, sp.zoo) or not same(B - A, a.value):
        return None
    ends = [x0 for x0 in (lo, hi) if x0 not in (sp.oo, -sp.oo)]
    show = lambda e, v: '$\\lim_{%s \\to %s} F(%s) = %s$' % (L(x), L(e), L(x), L(v)) if e in (sp.oo, -sp.oo) else '$F(%s) = %s$' % (L(e), L(sp.simplify(v)))
    return [node('Find an antiderivative $F(%s)$' % L(x), ns),
            node('Evaluate between the limits: %s and %s' % (show(hi, B), show(lo, A))),
            node('So $%s = %s$' % ('\\int_{%s}^{%s} %s\\,d%s' % (L(lo), L(hi), '\\left(%s\\right)' % L(f) if f.is_Add else L(f), L(x)), L(a.value)))]


# --- derivatives

def dd(f, x):
    return '\\frac{d}{d%s}%s' % (L(x), '\\left[%s\\right]' % L(f))


def deriv(f, x, depth=0):
    """Nodes that show d/dx f by the usual rules."""
    D = sp.diff(f, x)
    eq = '$%s = %s$' % (dd(f, x), L(sp.simplify(D) if sp.count_ops(D) < 40 else D))
    if not f.has(x):
        return [node('A constant: ' + eq)]
    if f == x:
        return []
    deep = depth < 3
    if f.is_Add:
        parts = [t for t in f.args if t.has(x)]
        return [node('Sum rule, term by term: ' + eq, [m for t in parts for m in deriv(t, x, depth + 1)] if deep and len(parts) > 1 else [])]
    if f.is_Mul:
        c, g = f.as_independent(x)
        if c != 1:
            return [node('Take the constant $%s$ outside: ' % L(c) + eq, deriv(g, x, depth + 1) if deep else [])]
        num, den = sp.fraction(sp.together(f))
        if den.has(x) and num != 1:
            return [node('Quotient rule, $(u/v)\' = (u\'v - uv\')/v^2$, with $u = %s$ and $v = %s$: ' % (L(num), L(den)) + eq,
                         (deriv(num, x, depth + 1) + deriv(den, x, depth + 1)) if deep else [])]
        u, v = f.args[0], sp.Mul(*f.args[1:])
        return [node('Product rule, $(uv)\' = u\'v + uv\'$, with $u = %s$ and $v = %s$: ' % (L(u), L(v)) + eq,
                     (deriv(u, x, depth + 1) + deriv(v, x, depth + 1)) if deep else [])]
    if f.is_Pow:
        b, e = f.args
        if not e.has(x):
            if b == x:
                return [node('Power rule: ' + eq)]
            return [node('Power rule and chain rule, with inner function $%s$: ' % L(b) + eq, deriv(b, x, depth + 1) if deep else [])]
        if not b.has(x):
            return [node('Exponential rule%s: ' % (' and chain rule' if e != x else '') + eq, deriv(e, x, depth + 1) if deep and e != x else [])]
        w = sp.exp(e * sp.log(b))
        return [node('Write $%s = %s$, then use the chain rule: ' % (L(f), L(w)) + eq, deriv(e * sp.log(b), x, depth + 1) if deep else [])]
    if isinstance(f, sp.Function) and len(f.args) == 1:
        g = f.args[0]
        outer = sp.diff(f.func(sp.Symbol('u')), sp.Symbol('u'))
        if g == x:
            return [node('Known derivative: ' + eq)]
        return [node('Chain rule: the outer function has derivative $%s$ at $u = %s$: ' % (L(outer), L(g)) + eq, deriv(g, x, depth + 1) if deep else [])]
    return [node(eq)]


def derivative(p, a):
    d = p.data
    x, f, n = d['x'], to_sympy(d['f']), d['n']
    ns = deriv(f, x)
    D = sp.diff(f, x)
    for k in range(2, n + 1):
        D2 = sp.diff(D, x)
        ns.append(node('Differentiate again%s: $%s = %s$' % ('' if k == n else ' (derivative %d)' % k,
                                                            '\\frac{d^{%d}}{d%s^{%d}}%s' % (k, L(x), k, '\\left[%s\\right]' % L(f)), L(sp.simplify(D2)))))
        D = D2
    if not same(D, a.value) or size(ns) > MOST:
        return None
    if sp.simplify(D) != a.value:
        ns.append(node('Simplify: $%s$' % L(a.value)))
    return ns


# --- limits

def lim(f, x, a, side):
    return sp.limit(f, x, a, side) if side in '+-' else sp.limit(f, x, a, '+-')


def quotient(num, den, x, a, side, depth):
    """The limit of num/den, kept as a quotient. (nodes, value) or None."""
    sd = side if side in ('+', '-') else '+-'
    at = '\\lim_{%s \\to %s%s}' % (L(x), L(a), '^%s' % side if side in ('+', '-') else '')
    P, Q = lim(num, x, a, sd), lim(den, x, a, sd)
    if P == 0 and Q == 0 or abs(P) == sp.oo and abs(Q) == sp.oo:
        kind = '\\frac{0}{0}' if P == 0 else '\\frac{\\infty}{\\infty}'
        n2, d2 = sp.diff(num, x), sp.diff(den, x)
        g = sp.simplify(n2 / d2)
        rest = limit_route(g, x, a, side, depth + 1)
        if rest is None:
            return None
        frac = lambda u, v: '\\frac{%s}{%s}' % (L(u), L(v))
        return [node("The form is $%s$. Use L'Hôpital's rule, differentiating the top and the bottom: $%s %s = %s %s%s$" % (
            kind, at, frac(num, den), at, frac(n2, d2), '' if g == n2 / d2 else ' = %s %s' % (at, L(g))))] + rest[0], rest[1]
    if Q != 0 and Q.is_finite and P.is_finite:
        return [node('The top tends to $%s$ and the bottom to $%s$, so the limit is $%s$' % (L(P), L(Q), L(sp.simplify(P / Q))))], P / Q
    if P.is_finite and abs(Q) == sp.oo:
        return [node('The top tends to $%s$ and the bottom grows without bound, so the limit is $0$' % L(P))], sp.Integer(0)
    return None


def limit_route(f, x, a, side, depth=0):
    """(nodes, value) or None."""
    if depth > 4:
        return None
    sd = side if side in ('+', '-') else '+-'
    at = '\\lim_{%s \\to %s%s}' % (L(x), L(a), '^%s' % side if side in ('+', '-') else '')
    if not f.has(x):
        return [node('This no longer depends on $%s$, so the limit is $%s$' % (L(x), L(f)))], f
    if a not in (sp.oo, -sp.oo):
        try:
            v = f.subs(x, a)
            if v.is_finite and not v.has(sp.nan, sp.zoo, sp.oo, sp.AccumBounds):
                return [node('The function is continuous there, so put $%s = %s$: $%s %s = %s$' % (L(x), L(a), at, L(f), L(sp.simplify(v))))], v
        except Exception:
            pass
    num, den = sp.fraction(sp.together(f))
    r = over_zero(num, den, x, a, side, at)
    if r:
        return r
    r = gamma_ratio(f, x, a, side, depth)
    if r:
        return r
    if den.has(x):
        r = quotient(num, den, x, a, side, depth)
        if r:
            return r
    if f.is_Pow and f.args[1].has(x) and f.args[0].has(x):
        b, e = f.args
        h = e * sp.log(b)
        rest = None
        if lim(sp.log(b), x, a, sd) == 0 and abs(lim(e, x, a, sd)) == sp.oo:
            q = quotient(sp.log(b), 1 / e, x, a, side, depth + 1)
            if q:
                rest = [node('The form is $0 \\cdot \\infty$. Write it as a fraction: $%s = \\frac{%s}{%s}$' % (L(h), L(sp.log(b)), L(1 / e)))] + q[0], q[1]
        rest = rest or limit_route(h, x, a, side, depth + 1)
        if rest is None:
            return None
        v = sp.exp(rest[1])
        return [node('Write $%s = e^{%s}$ and find the limit of the exponent' % (L(f), L(h)), rest[0]),
                node('So the limit is $e^{%s}%s$' % (L(rest[1]), '' if sp.latex(v) == 'e^{%s}' % sp.latex(rest[1]) else ' = %s' % L(v)))], v
    if f.is_Mul:
        c, g = f.as_independent(x)
        if c != 1:
            rest = limit_route(g, x, a, side, depth + 1)
            if rest:
                return [node('Take the constant $%s$ outside' % L(c))] + rest[0], c * rest[1]
        fs = [t for t in f.args if t.has(x)]
        if len(fs) == 2:
            best = None
            for u, v in (fs, fs[::-1]):
                if lim(u, x, a, sd) == 0 and abs(lim(v, x, a, sd)) == sp.oo:
                    for top, bottom in ((u, 1 / v), (v, 1 / u)):
                        q = quotient(top, bottom, x, a, side, depth + 1)
                        if q and (best is None or size(q[0]) < size(best[1][0])):
                            best = ((top, bottom), q)
            if best:
                (top, bottom), q = best
                return [node('The form is $0 \\cdot \\infty$. Write it as a fraction: $%s = \\frac{%s}{%s}$' % (L(f), L(top), L(bottom)))] + q[0], q[1]
    try:
        t = sp.Symbol('t', positive=True)
        g = f.subs(x, 1 / t) if a == sp.oo else f.subs(x, -1 / t) if a == -sp.oo else f.subs(x, a + t) if side != '-' else f.subs(x, a - t)
        s = sp.series(g, t, 0, 3).removeO()
        lead = sp.limit(s, t, 0, '+')
        if lead.is_finite and same(lead, lim(f, x, a, sd)):
            w = {sp.oo: '1/t', -sp.oo: '-1/t'}.get(a, ('%s %s t' % (L(a), '-' if side == '-' else '+')) if a != 0 else '-t' if side == '-' else 't')
            return [node('Put $%s = %s$ and expand for small $t > 0$: $%s = %s + \\dots$' % (L(x), w, L(f), L(s))),
                    node('As $t \\to 0^+$ this tends to $%s$' % L(lead))], lead
    except Exception:
        pass
    return None


def over_zero(num, den, x, a, side, at):
    """c/0 with c != 0: the quotient grows without bound, with the sign of the denominator on that side."""
    if a in (sp.oo, -sp.oo) or not den.has(x):
        return None
    try:
        nv, dv = sp.simplify(num.subs(x, a)), sp.simplify(den.subs(x, a))
    except Exception:
        return None
    if dv != 0 or not nv.is_finite or nv == 0 or not nv.is_real:
        return None
    signs = {}
    for sd, h in (('+', sp.Rational(1, 10**8)), ('-', -sp.Rational(1, 10**8))):
        signs[sd] = sp.sign(sp.N(den.subs(x, a + h)))
    if side in ('+', '-'):
        sg = signs[side]
    elif signs['+'] == signs['-']:
        sg = signs['+']
    else:
        return None
    if sg == 0:
        return None
    v = sp.sign(nv) * sg * sp.oo
    where = {'+': 'just to the right of', '-': 'just to the left of'}.get(side, 'on both sides of')
    return [node('Putting $%s = %s$ gives $\\frac{%s}{0}$: the numerator tends to $%s$ and the denominator $%s$ to 0, and it is %s %s $%s$' % (
                L(x), L(a), L(nv), L(nv), L(den), 'positive' if sg > 0 else 'negative', where, L(a))),
            node('So the quotient grows without bound: $%s %s = %s$' % (at, L(num / den), L(v)))], v


def gamma_ratio(f, x, a, side, depth):
    """Gamma(x + p)/Gamma(x + q) ~ x^{p - q} as x -> oo (from Stirling's formula)."""
    if a != sp.oo:
        return None
    gs = [(u.as_base_exp()) for u in sp.Mul.make_args(f) if isinstance(u.as_base_exp()[0], sp.gamma)]
    top = [g.args[0] for g, e in gs if e == 1]
    bot = [g.args[0] for g, e in gs if e == -1]
    if len(top) != 1 or len(bot) != 1 or len(gs) != 2:
        return None
    p, q = sp.simplify(top[0] - x), sp.simplify(bot[0] - x)
    if p.has(x) or q.has(x):
        return None
    rest = sp.simplify(f * sp.gamma(bot[0]) / sp.gamma(top[0]))
    g = sp.powsimp(rest * x**(p - q), force=True)
    head = 'By Stirling\'s formula, $\\frac{\\Gamma(%s + p)}{\\Gamma(%s + q)} \\sim %s^{p - q}$ as $%s \\to \\infty$; here $\\frac{%s}{%s} \\sim %s$' % (
        L(x), L(x), L(x), L(x), L(sp.gamma(top[0])), L(sp.gamma(bot[0])), L(x**(p - q)))
    if not g.has(x):
        return [node(head + ', so the whole expression tends to $%s$' % L(g))], g
    r = limit_route(g, x, a, side, depth + 1)
    if not r:
        return None
    return [node(head), node('So the limit is that of $%s$' % L(g), r[0])], r[1]


def limit_steps(p, a):
    d = p.data
    r = limit_route(to_sympy(d['f']), d['x'], d['a'], d.get('side', '+-'))
    if r is None or not same(r[1], a.value) and r[1] != a.value or size(r[0]) > MOST:
        return None
    return r[0]


# --- equations

def roots_text(x, rs):
    return ',\\ '.join('%s = %s' % (L(x), L(r)) for r in rs) if rs else '\\text{no solution}'


def polynomial(f, x):
    """(nodes, roots) for a polynomial equation f(x) = 0, or None."""
    f = sp.expand(f)
    if not f.has(x) or not f.is_polynomial(x):
        return None
    P = sp.Poly(f, x)
    n = P.degree()
    if n == 1:
        c1, c0 = P.all_coeffs()
        r = sp.simplify(-c0 / c1)
        return [node('A linear equation: $%s = 0$, so $%s = %s$' % (L(f), L(x), L(r)))], [r]
    if n == 2:
        A, B, C = P.all_coeffs()
        D = sp.expand(B**2 - 4 * A * C)
        rs = list(dict.fromkeys(sp.simplify((-B + s * sp.sqrt(D)) / (2 * A)) for s in (1, -1)))
        return [node('A quadratic, $a%s^2 + b%s + c = 0$, with $a = %s$, $b = %s$, $c = %s$' % (L(x), L(x), L(A), L(B), L(C))),
                node('The discriminant is $b^2 - 4ac = %s$' % L(D)),
                node('The quadratic formula $%s = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}$ gives $%s$' % (L(x), roots_text(x, rs)))], rs
    F = sp.factor(f)
    if F == f or not F.is_Mul and not F.is_Pow:
        return None
    parts, rs = [], []
    key = lambda g: [sp.re(z).evalf() for z in sp.solve(g, x)] if g.has(x) else []
    for g in sorted(sp.Mul.make_args(F), key=lambda g: (key(g) or [0]) if all(z.is_number for z in key(g)) else [0]):
        g = g.args[0] if g.is_Pow and g.args[1].is_Integer else g
        if not g.has(x):
            continue
        r = sp.solve(g, x)
        rs += [z for z in r if z not in rs]
        parts.append(node('$%s = 0$ gives $%s$' % (L(g), roots_text(x, r))))
    return [node('Factor: $%s = %s$' % (L(f), L(F))), node('A product is zero when one of its factors is zero', parts)], rs


def equation(f, x, depth=0):
    """(nodes, roots, original) for f(x) = 0. Steps that may add roots (squaring, clearing denominators) are
    followed by a check of every root in the equation as it was before them."""
    if depth > 4:
        return None
    r = polynomial(f, x)
    if r:
        return r
    num, den = sp.fraction(sp.together(f))
    if den.has(x) and not f.has(sp.exp, sp.log) and not any(z.is_Pow and not z.exp.is_Integer for z in sp.preorder_traversal(f)):
        rest = equation(sp.expand(num), x, depth + 1)
        if rest is None:
            return None
        ns, rs = rest
        keep = [z for z in rs if sp.simplify(den.subs(x, z)) != 0]
        out = [node('Bring everything over one denominator: $%s = \\frac{%s}{%s}$. Multiply by $%s$, which must not be zero: $%s = 0$' % (
            L(f), L(num), L(den), L(den), L(sp.expand(num))), ns)]
        if len(keep) != len(rs):
            out.append(node('Drop $%s$: it makes the denominator zero' % roots_text(x, [z for z in rs if z not in keep])))
        return out, keep
    terms = sp.Add.make_args(f)
    hard = [t for t in terms if t.has(x) and not t.is_polynomial(x)]
    if len(hard) != 1 or f.has(sp.sinh, sp.cosh, sp.tanh):
        return exponentials(f, x, depth)
    g = hard[0]
    rhs = sp.expand(g - f)
    c, g = g.as_independent(x, as_Add=False)
    rhs = sp.simplify(rhs / c)
    lead = 'Write it as $%s = %s$. ' % (L(g), L(rhs)) if len(terms) > 1 or c != 1 else ''
    if isinstance(g, sp.exp):
        rest = equation(g.args[0] - sp.log(rhs), x, depth + 1) if rhs.is_positive is not False else None
        if rest is None:
            return None
        return [node(lead + 'Take the natural logarithm of both sides: $%s = %s$' % (L(g.args[0]), L(sp.log(rhs))), rest[0] if g.args[0] != x else [])], rest[1]
    if g.is_Pow and g.exp.has(x) and not g.base.has(x) and g.base.is_positive and g.base != 1:
        if rhs.is_positive is False:
            return None
        v = sp.simplify(sp.log(rhs, g.base))
        rest = equation(g.exp - v, x, depth + 1)
        if rest is None:
            return None
        return [node(lead + 'Take the logarithm to base $%s$ of both sides: $%s = \\log_{%s} %s = %s$' % (L(g.base), L(g.exp), L(g.base), L(rhs), L(v)),
                     rest[0] if g.exp != x else [])], rest[1]
    if isinstance(g, sp.log):
        rest = equation(g.args[0] - sp.exp(rhs), x, depth + 1)
        if rest is None:
            return None
        return [node(lead + 'Raise $e$ to both sides: $%s = %s$' % (L(g.args[0]), L(sp.exp(rhs))), rest[0] if g.args[0] != x else [])], rest[1]
    if g.is_Pow and g.exp == sp.Rational(1, 2):
        inner = g.base
        rest = equation(sp.expand(inner - rhs**2), x, depth + 1)
        if rest is None:
            return None
        ns, rs = rest
        checks, keep = [], []
        for z in rs:
            left, right = sp.simplify(g.subs(x, z)), sp.simplify(rhs.subs(x, z))
            ok = sp.simplify(left - right) == 0
            if ok:
                keep.append(z)
            checks.append(node('$%s = %s$: the left side is $%s$ and the right side is $%s$, so it %s' % (
                L(x), L(z), L(left), L(right), 'works' if ok else 'does not')))
        return [node(lead + 'Square both sides: $%s = %s$' % (L(inner), L(sp.expand(rhs**2))), ns),
                node('Squaring can add solutions, so put each back into $%s = %s$' % (L(g), L(rhs)), checks)], keep
    return None


def exponentials(f, x, depth):
    """A polynomial in b^x and b^(-x), such as 4^x - 3 2^x + 2 = 0: u = b^x."""
    hyperbolic = f.has(sp.sinh, sp.cosh, sp.tanh)
    if hyperbolic:
        f = sp.numer(sp.together(f.rewrite(sp.exp)))
    ps = {q for q in sp.powsimp(sp.expand(f)).atoms(sp.Pow, sp.exp) if q.as_base_exp()[1].has(x)}
    if not ps or any(q.as_base_exp()[0].has(x) or not q.as_base_exp()[0].is_positive for q in ps):
        return None
    rate = {q: sp.expand(q.as_base_exp()[1] * sp.log(q.as_base_exp()[0])).coeff(x) for q in sp.expand(f, power_exp=True).atoms(sp.Pow, sp.exp) if q.as_base_exp()[1].has(x)}
    if any(sp.expand(q.as_base_exp()[1]).subs(x, 0) != 0 for q in rate):
        return None
    low = min(rate.values(), key=lambda r: abs(sp.N(r)))
    low = low if sp.N(low) > 0 else -low
    n = {q: sp.nsimplify(sp.simplify(sp.expand_log(r, force=True) / sp.expand_log(low, force=True))) for q, r in rate.items()}
    if any(not m.is_Integer or abs(m) > 6 for m in n.values()):
        return None
    u = sp.Symbol('u', positive=True)
    b = sp.simplify(sp.exp(low))
    g = sp.expand(sp.expand(f, power_exp=True).subs({q: u**m for q, m in n.items()}))
    if g.has(x):
        return None
    k = -min([0] + [int(m) for m in n.values()])
    v = sp.Symbol('u')
    h = sp.expand(g * u**k).subs(u, v)
    r = equation(h, v, depth + 1)
    if not r:
        return None
    ns, roots = r
    keep = [z for z in roots if z.is_positive]
    if any(z.is_positive is None for z in roots):
        return None
    base = L(b**x)
    out = [node('Write the hyperbolic functions with exponentials: $%s = 0$' % L(f))] if hyperbolic else []
    out += [node('Put $u = %s$, which is positive for real $%s$: $%s = 0$%s' % (base, L(x), L(h), ' (multiplied by $%s$)' % L(v**k) if k else ''), ns)]
    if len(keep) < len(roots):
        out.append(node('Drop $%s$: $u$ must be positive' % roots_text(v, [z for z in roots if z not in keep])))
    rs = [sp.simplify(sp.log(z) / low) for z in keep]
    return out + [node('From $%s = u$: $%s$' % (base, roots_text(x, rs)))], rs


def system(eqs, xs):
    """(nodes, solutions as tuples) for a system, or None."""
    from .worked_matrix import gauss, reduce_nodes, show
    try:
        A, b = sp.linear_eq_to_matrix(eqs, xs)
        linear = not any(e.has(*xs) for e in A) and not b.has(*xs)
    except (sp.PolynomialError, ValueError, TypeError):
        linear = False
    if linear:
        M = A.row_join(b)
        if M.free_symbols:
            return None
        groups, R, piv = gauss(M)
        if piv != list(range(len(xs))):
            return None
        return [node('Write the system as an augmented matrix: $%s$' % show(M))] + reduce_nodes(M, groups, 'Row-reduce it (Gauss–Jordan elimination)') + [
            node('Read off the solution: $%s$' % ',\\ '.join('%s = %s' % (L(x), L(R[i, -1])) for i, x in enumerate(xs)))], [tuple(R[i, -1] for i in range(len(xs)))]
    if len(eqs) != 2 or len(xs) != 2:
        return None
    for i, j in ((0, 1), (1, 0)):
        for v in xs:
            if sp.degree(eqs[i], v) != 1 or sp.Poly(eqs[i], v).all_coeffs()[0].has(*xs):
                continue
            w = xs[1] if v == xs[0] else xs[0]
            sol = sp.solve(eqs[i], v)[0]
            g = sp.expand(sp.together(eqs[j].subs(v, sol)))
            g = sp.expand(sp.fraction(sp.together(g))[0])
            rest = equation(g, w)
            if rest is None:
                continue
            ns, rs = rest
            back = [(z, sp.simplify(sol.subs(w, z))) for z in rs]
            out = [node('From the %s equation, $%s = %s$' % ('first' if i == 0 else 'second', L(v), L(sol))),
                   node('Put it into the %s equation: $%s = 0$' % ('second' if j == 1 else 'first', L(g)), ns),
                   node('Then $%s = %s$ gives $%s$' % (L(v), L(sol), ',\\ '.join('%s = %s \\Rightarrow %s = %s' % (L(w), L(z), L(v), L(u)) for z, u in back)))]
            sols = [tuple(u if x == v else z for x in xs) for z, u in back]
            return out, sols
    return None


def solve_steps(p, a):
    d = p.data
    xs, eqs = d['xs'], [to_sympy(e) for e in d['eqs']]
    if len(xs) == 1 and len(eqs) == 1:
        r = equation(eqs[0], xs[0])
        return (r[0], list(r[1])) if r else None
    from .worked_systems import more
    theirs = list(a.value.args) if isinstance(a.value, sp.FiniteSet) else [a.value]
    try:
        r = system(eqs, xs)
    except Exception:
        r = None
    return r if r and agrees(r[1], theirs) else next((q for q in more(eqs, xs) if agrees(q[1], theirs)), None)


def solve_checked(p, a):
    xs, eqs = p.data['xs'], p.data['eqs']
    single = len(xs) == 1 and len(eqs) == 1
    from .problem import Answer, Problem
    if single and p.data.get('gone') and to_sympy(eqs[0]).is_polynomial(xs[0]) and isinstance(a.value, sp.FiniteSet):      # solve it all, then leave out where it divides by 0
        every = sp.solve(to_sympy(eqs[0]), xs[0])
        out = [z for z in every if any(sp.simplify(to_sympy(g).subs(xs[0], z)) == 0 for g in p.data['gone'])]
        if out:
            ns = solve_checked(Problem('solve', p.text, {**p.data, 'gone': []}, p.letters, p.conditions, p.assumed), Answer(sp.FiniteSet(*every), a.engine))
            return ns and ns + [node('The equation as it was typed divides by zero at $%s$, so that is not a solution' % ',\\ '.join('%s = %s' % (L(xs[0]), L(z)) for z in out))]
    everything = list(a.value.args) if isinstance(a.value, sp.FiniteSet) else [a.value]
    try:
        r = solve_steps(p, a)
    except Exception:
        r = None
    if single and not (r and not any(sp.sympify(z).has(sp.CRootOf) for z in r[1]) and agrees(r[1], everything)):
        from .worked_roots import steps
        return steps(to_sympy(eqs[0]), xs[0], everything, p.letters)
    if not r:
        return None
    ns, mine = r
    theirs = list(a.value.args) if isinstance(a.value, sp.FiniteSet) else [a.value]
    return ns if agrees(mine, theirs) else None


# --- differential equations

METHOD = {'separable': 'separable: put every ${y}$ on one side and every ${x}$ on the other, then integrate both sides',
          '1st_linear': 'first-order linear: multiply by the integrating factor $e^{{\\int P\\,d{x}}}$',
          'Bernoulli': 'a Bernoulli equation: substitute $v = {y}^{{1-n}}$ to make it linear',
          '1st_exact': 'exact: find a potential function whose level curves are the solutions',
          '1st_homogeneous_coeff_best': 'homogeneous: substitute ${y} = v\\,{x}$',
          'nth_linear_euler_eq_homogeneous': 'a Cauchy–Euler equation: try ${y} = {x}^r$',
          'nth_linear_constant_coeff_undetermined_coefficients': 'linear with constant coefficients; a particular solution comes from undetermined coefficients',
          'nth_linear_constant_coeff_variation_of_parameters': 'linear with constant coefficients; a particular solution comes from variation of parameters',
          'nth_linear_constant_coeff_homogeneous': 'linear with constant coefficients and no right-hand side',
          'nth_linear_euler_eq_nonhomogeneous_undetermined_coefficients': 'a Cauchy–Euler equation with a right-hand side: try ${y} = {x}^r$ for the homogeneous part, '
                                                                          'and find a particular solution by undetermined coefficients',
          'nth_order_reducible': 'missing ${y}$ itself: put $p = {y}\'$, which leaves an equation of lower order for $p$; solve it, then integrate $p$',
          '2nd_linear_bessel': "Bessel's equation $x^2 {y}'' + x {y}' + (x^2 - \\nu^2) {y} = 0$ (after scaling ${x}$): its solutions are the Bessel functions "
                               "$J_\\nu$ and $Y_\\nu$, found as power series by Frobenius' method",
          '2nd_linear_airy': "Airy's equation ${y}'' = {x}\\,{y}$ (after scaling ${x}$): its solutions are the Airy functions $\\operatorname{{Ai}}$ and "
                             "$\\operatorname{{Bi}}$, found as power series"}


def linear_parts(e, Y):
    """e = 0 as c0 y + c1 y' + ... = g: ([c0, c1, ...], g), or (None, None) when it is not linear."""
    c = [sp.diff(e, Yk) for Yk in Y]
    if any(sp.simplify(q).has(*Y) for q in c):
        return None, None
    g = sp.simplify(e.xreplace({Yk: sp.S.Zero for Yk in Y}))
    return [sp.simplify(q) for q in c], -g


def particular(hint, ch, g, x, name):
    """Steps to one solution of the full equation; [] when they cannot be shown right."""
    from sympy.solvers.ode.nonhomogeneous import _undetermined_coefficients_match
    c, yp = ch.all_coeffs()[::-1], r'%s_p' % name
    put = lambda f: sum(q * f.diff(x, k) for k, q in enumerate(c))
    f = sp.Function(name)(x)
    if 'undetermined' in hint:
        m = _undetermined_coefficients_match(sp.expand(g), x, f, put(f))
        T = sorted(m.get('trialset') or [], key=lambda t: (-sp.degree(t, x) if t.is_polynomial(x) else 0, sp.default_sort_key(t)))
        if not m.get('test') or not T or len(T) > 6:
            return []
        A = sp.symbols('A:%d' % len(T)) if len(T) > 3 else sp.symbols('A B D')[:len(T)]
        trial = sum(q * t for q, t in zip(A, T))
        rest = sp.expand(sp.expand(put(trial) - g, trig=False))
        eqs = {}
        for t in sp.Add.make_args(rest):
            k, u = t.as_independent(x, as_Add=False)
            eqs[u] = eqs.get(u, 0) + k
        sol = sp.solve(list(eqs.values()), A, dict=True)
        if len(sol) != 1 or set(sol[0]) != set(A):
            return []
        v = sp.expand(trial.subs(sol[0]))
        if sp.simplify(put(v) - g) != 0:
            return []
        deep = [max([k for k in (1, 2, 3, 4) if sp.simplify(put(sp.expand(t / x**k))) == 0] or [0]) for t in T]
        more = min([k for k in deep if k] or [0])
        eq = sp.simplify(put(trial))
        return [node('For the right side try $%s = %s$%s' % (yp, ' + '.join(L(q * t) for q, t in zip(A, T)), ', multiplied by $%s$ because the usual trial function has a part that solves the equation without the right side' % L(x**more) if more else ''),
                     [node('Put it in: $%s = %s$' % (L(eq), L(g))), node('Compare the coefficients: $%s$' % ',\\ '.join('%s = %s' % (L(q), L(sol[0][q])) for q in A))]),
                node('So one solution of the full equation is $%s = %s$' % (yp, L(v)))]
    if len(c) != 3:
        return []
    R = sp.roots(ch)
    if sum(R.values()) != 2:
        return []
    R = sorted(R, key=sp.default_sort_key)
    if len(R) == 1:
        y1, y2 = sp.exp(R[0] * x), x * sp.exp(R[0] * x)
    elif all(q.is_real for q in R):
        y1, y2 = (sp.exp(q * x) for q in R)
    elif all(q.is_number for q in R):
        u, w = sp.re(R[0]), sp.Abs(sp.im(R[0]))
        y1, y2 = sp.exp(u * x) * sp.cos(w * x), sp.exp(u * x) * sp.sin(w * x)
    else:
        return []
    W, h = sp.simplify(y1 * y2.diff(x) - y2 * y1.diff(x)), g / c[2]
    a, b = sp.simplify(y2 * h / W), sp.simplify(y1 * h / W)
    ns = [node('Two solutions without the right side are $y_1 = %s$ and $y_2 = %s$, with the Wronskian $W = y_1 y_2\' - y_2 y_1\' = %s$' % (L(y1), L(y2), L(W))),
          node('For $%s\'\'$ with the coefficient 1 the right side is $q = %s$, and one solution is $%s = -y_1 \\int \\frac{y_2\\,q}{W}\\,d%s + y_2 \\int \\frac{y_1\\,q}{W}\\,d%s = -%s \\int %s\\,d%s + %s \\int %s\\,d%s$' % (
              name, L(h), yp, L(x), L(x), L(y1), L(a), L(x), L(y2), L(b), L(x)))]
    return ns


def ode_steps(p, a):
    from .types.ode import function
    d = p.data
    y, eq = function(p)
    x, name = d['x'], d['f']
    eq = to_sympy(eq)
    hints = sp.classify_ode(eq, y)
    hint = next((h for h in METHOD if h in hints), None)
    if hint is None or hint in ('nth_order_reducible',) and not d['ics'] and 'separable' not in hints:
        r = shifted(eq, y, x, d, a)
        if r:
            return r
    if hint is None:
        return None
    Y = d['Y']
    show = {Yk: sp.Symbol(name + "'" * k if k < 4 else '%s^{(%d)}' % (name, k)) for k, Yk in enumerate(Y)}
    Lx, Rx = to_sympy(d['L']), to_sympy(d['R'])
    order = lambda t: max([k for k, Yk in enumerate(Y) if t.has(Yk)] or [-1])
    terms = sorted(sp.Add.make_args(sp.expand(Lx)), key=order, reverse=True)
    lhs = ''
    for i, t in enumerate(terms):
        z = L(t.xreplace(show))
        lhs += z if i == 0 else (' - ' + z[1:].lstrip() if z.startswith('-') else ' + ' + z)
    ns = [node('The equation $%s = %s$ is %s' % (lhs, L(Rx.xreplace(show)), METHOD[hint].format(y=L(sp.Symbol(name)), x=L(x))))]
    if hint == '1st_linear' and len(Y) == 2:
        c, g = linear_parts(Lx - Rx, Y)
        if c and c[1] != 0:
            P, Q = sp.simplify(c[0] / c[1]), sp.simplify(g / c[1])
            mu = sp.simplify(sp.exp(sp.integrate(P, x)))
            yv = L(sp.Symbol(name))
            ns.append(node("In the form $%s' + P%s = Q$: $P = %s$ and $Q = %s$, so the factor is $\\mu = %s$ and $\\left(\\mu %s\\right)' = \\mu Q = %s$" % (
                yv, yv, L(P), L(Q), L(mu), yv, L(sp.simplify(mu * Q)))))
            I = sp.integrate(sp.simplify(mu * Q), x)
            if not I.has(sp.Integral):
                ns.append(node('Integrate both sides: $\\mu %s = %s + C_{1}$, then divide by $\\mu$' % (yv, L(sp.simplify(I)))))
    if hint.startswith('nth_linear_constant_coeff'):
        r = sp.Symbol('r')
        c, g = linear_parts(Lx - Rx, Y)
        ch = sp.expand(sum(q * r**k for k, q in enumerate(c))) if c else x
        if ch.has(r) and not ch.has(x) and sp.Poly(ch, r).LC().could_extract_minus_sign():
            ch, g = -ch, -g
        if not ch.has(x) and ch.has(r):
            roots = sp.roots(sp.Poly(ch, r))
            roots = sorted(roots.items(), key=lambda q: [sp.re(q[0]).evalf(), sp.im(q[0]).evalf()] if q[0].is_number else [0, 0])
            ns.append(node('Try $%s = e^{r%s}$. The characteristic equation is $%s = 0$, with roots $%s$' % (
                L(sp.Symbol(name)), L(x), L(ch), ',\\ '.join('r = %s%s' % (L(k), '\\ (\\text{twice})' if m == 2 else '' if m == 1 else '\\ (%d\\ \\text{times})' % m) for k, m in roots))))
            if g != 0:
                ns += particular(hint, sp.Poly(ch, r), g, x, name)
    gen = sp.dsolve(eq, y, hint=hint)
    if hint == '1st_homogeneous_coeff_best' and len(Y) == 2:
        v, s = sp.Symbol('v'), sp.solve(Lx - Rx, Y[1])
        F = sp.simplify(s[0].subs(Y[0], v * x)) if len(s) == 1 else x
        if not F.has(x) and sp.simplify(F - v) != 0:
            ns.append(node("Then $%s' = v + %s\\,v'$, so $%s\\,v' = %s$" % (L(sp.Symbol(name)), L(x), L(x), L(sp.simplify(F - v)))))
            ns.append(node('Separate the variables: $\\int %s\\,dv = \\int \\frac{d%s}{%s}$' % (L(sp.simplify(1 / (F - v))), L(x), L(x))))
        if isinstance(gen, sp.Eq) and gen.lhs == y:
            gen = sp.Eq(y, sp.expand_log(gen.rhs, force=True))
    if isinstance(gen, sp.Eq) and hint.startswith('nth_linear'):
        from .odemore import real_logs
        gen = real_logs(gen, eq, x, to_sympy(d['ics'][0][1]) if d['ics'] else sp.Rational(1, 2))
    if isinstance(gen, list) and d['ics'] and all(isinstance(g, sp.Eq) and g.lhs == y for g in gen):
        branch = None                                   # several branches, such as y = +-sqrt(...): the one that meets the condition
        for g in gen:
            Cs = sorted((c for c in g.rhs.free_symbols - eq.free_symbols - {x} if c.name.startswith('C')), key=str)
            conds = [sp.Eq((g.rhs.diff(x, k) if k else g.rhs).subs(x, a0), v) for k, a0, v in d['ics']]
            try:
                sol = sp.solve(conds, Cs, dict=True)
            except Exception:
                continue
            if len(sol) == 1 and same(sp.simplify(g.rhs.subs(sol[0])), a.value):
                branch = g
        if branch is None:
            return None
        ns.append(node('General solution: $%s$, one branch for each sign' % ',\\quad '.join('%s = %s' % (L(y), L(g.rhs)) for g in gen)))
        gen = branch
        ns.append(node('The condition $%s(%s) = %s$ picks the branch $%s = %s$' % (
            name, L(d['ics'][0][1]), L(d['ics'][0][2]), L(y), L(gen.rhs))))
    elif not isinstance(gen, sp.Eq) or gen.lhs != y:
        return None
    else:
        nus = sorted({b.args[0] for b in gen.rhs.atoms(sp.besselj)}, key=str) if hint == '2nd_linear_bessel' else []
        ns.append(node('%sGeneral solution: $%s = %s$' % ('Here $\\nu = %s$. ' % L(nus[0]) if len(nus) == 1 else '', L(y), L(gen.rhs))))
    final = gen.rhs
    if d['ics']:
        Cs = sorted((c for c in final.free_symbols - eq.free_symbols - {x} if c.name.startswith('C')), key=str)
        conds = [sp.Eq((final.diff(x, k) if k else final).subs(x, a0), v) for k, a0, v in d['ics']]
        sol = sp.solve(conds, Cs, dict=True)
        if len(sol) != 1:
            return None
        sol = sol[0]
        ns.append(node('Use the conditions $%s$ to find the constants: $%s$' % (
            ',\\ '.join('%s(%s) = %s' % (name + "'" * k, L(a0), L(v)) for k, a0, v in d['ics']), ',\\ '.join('%s = %s' % (L(c), L(sol[c])) for c in Cs if c in sol)),
            [node("From $%s(%s) = %s$: $%s$" % (name + "'" * k, L(a0), L(v), L(c))) for (k, a0, v), c in zip(d['ics'], conds)]))
        final = sp.simplify(final.subs(sol))
        if final.free_symbols & set(Cs) or not same(final, a.value):
            return None
        ns.append(node('So $%s = %s$' % (L(y), L(a.value))))
    elif isinstance(a.value, sp.FiniteSet):
        return None
    else:
        mine = [c for c in final.free_symbols if c.name.startswith('C')]
        theirs = [c for c in a.value.free_symbols if c.name.startswith('C')]
        if len(mine) != len(theirs):
            return None
        if not solves(eq, y, a.value):
            return None
    return ns if size(ns) <= MOST else None


def solves(eq, y, value):
    """Whether y = value satisfies eq. ln|u| has the derivative of ln u, so the check is tried first without the absolute
    values inside logarithms, which make SymPy split it into cases and can take seconds; the full check is the fallback."""
    bare = value.replace(lambda q: isinstance(q, sp.log) and isinstance(q.args[0], sp.Abs), lambda q: sp.log(q.args[0].args[0]))
    if bare != value and sp.checkodesol(eq, sp.Eq(y, bare))[0] is True:
        return True
    return sp.checkodesol(eq, sp.Eq(y, value))[0] is True


def trial_steps(p, a):
    """A linear equation by a trial solution: the steps of gr/trial.py."""
    from .trial import NotThisKind, solve
    d = p.data
    x, name = d['x'], sp.Symbol(d['f'])
    try:
        r = solve(d)
    except NotThisKind:
        return None
    if r['g'] == 0 or not same(r['value'], a.value):
        return None
    lhs = ''
    for k in range(d['n'], -1, -1):
        if r['c'][k] != 0:
            z = L(r['c'][k] * sp.Symbol(d['f'] + "'" * k))
            lhs += z if not lhs else ' - ' + z[1:].lstrip() if z.startswith('-') else ' + ' + z
    g, P, H = r['g'], r['particular'], r['homogeneous']
    poles = any(sp.denom(sp.together(t)).subs(sp.exp(x), 1).has(x) for t in sp.Add.make_args(g) if not t.has(sp.exp))
    kinds = [w for w, on in (('logarithms', g.has(sp.log)), ('negative powers', poles), ('exponentials', g.has(sp.exp, sp.sinh, sp.cosh)),
                             ('sines and cosines', g.has(sp.sin, sp.cos))) if on] or ['powers of $%s$' % L(x)]
    ns = [node('The equation is linear: $%s = %s$' % (lhs, L(g))),
          node('Try a solution with the kinds of terms the right side can come from (%s), each with an unknown coefficient. Put it into the '
               'equation and match the terms on both sides: this gives linear equations for the coefficients' % ', '.join(kinds)),
          node('They give the particular solution $%s_p = %s$' % (L(name), L(P)))]
    conds = ',\\ '.join('%s(%s) = %s' % (d['f'] + "'" * k, L(a0), L(v)) for k, a0, v in d['ics'])
    if H:
        ns.append(node('With $0$ on the right side, the equation has the solutions $%s$. Add them with constants: $%s = %s_p + %s$' % (
            ',\\ '.join(L(h) for h in H), L(name), L(name), ' + '.join('C_{%d}\\,%s' % (i + 1, L(h)) for i, h in enumerate(H)))))
        if d['ics']:
            ns.append(node('Choose the constants to meet $%s$' % conds))
    elif r['free']:
        ns.append(node('Some coefficients stay free, because their terms solve the equation with $0$ on the right side. Choose them to meet $%s$' % conds))
    else:
        ns.append(node('This already meets $%s$' % conds))
    return ns + [node('So $%s = %s$' % (L(sp.Function(d['f'])(x)), L(a.value)))]


def separate_steps(p, a):
    """A nonlinear equation by separating variables: the steps of gr/separate.py."""
    from .separate import NotThisKind, solve
    try:
        value, conds, ns = solve(p.data)
    except NotThisKind:
        return None
    mine, theirs = ([*v.args] if isinstance(v, sp.FiniteSet) else [v] for v in (value, a.value))
    if len(mine) != len(theirs) or not all(any(same(m, t) for t in theirs) for m in mine):
        return None
    y = L(sp.Function(p.data['f'])(p.data['x']))
    return ns + [node('Solve for $%s$: $%s$' % (L(sp.Symbol(p.data['f'])), ',\\quad '.join('%s = %s' % (y, L(t)) for t in theirs)))]


def ode_routes(p, a):
    """The usual methods first, unless the right side has logarithms or poles, where they lead to hard integrals."""
    d = p.data
    x = d['x']
    from .odemore import conditions
    b = conditions(d) if d['ics'] else None
    if b and b['kind'] == 'many':
        y, rows = L(sp.Symbol(d['f'])), []
        for k, at, v in d['ics']:
            rows.append(node("$%s%s(%s) = %s$ gives $%s = %s$" % (y, "'" * k, L(at), L(v), L(sp.simplify(sp.diff(b['general'], x, k).subs(x, at))), L(v))))
        return [node('Without the conditions the solution is $%s = %s$' % (y, L(b['general']))), node('Put in the conditions', rows),
                node('These leave a constant free, so there are infinitely many solutions: $%s = %s$' % (y, L(a.value)))]
    g = sp.expand(-to_sympy(d['eq']).xreplace({Yk: sp.Integer(0) for Yk in d['Y']}))
    hard = a.engine == 'trial' and (g.has(sp.log) or any(sp.denom(t).has(x) for t in sp.Add.make_args(g)) or
                                    d['n'] > 1 and any(sp.diff(d['eq'], Yk).has(x) for Yk in d['Y']))
    from . import worked_methods
    if a.engine in worked_methods.ROUTES:                 # the textbook methods: their own steps, else none
        try:                                              # a linear equation is shown the usual way, whichever engine answered
            eq = to_sympy(d['eq'])
            linear = sp.Poly(eq, *d['Y']).total_degree() <= 1 and not any(c.has(*d['Y']) for c in sp.Poly(eq, *d['Y']).coeffs())
        except Exception:
            linear = False
        if linear:
            try:
                with limit(5):
                    ns = ode_steps(p, a)
            except (TimeUp, Exception):
                ns = None
            if ns:
                return ns
        for route in worked_methods.ROUTES[a.engine]:
            try:
                with limit(12):
                    ns = route(p, a)
            except (TimeUp, Exception):
                ns = None
            if ns:
                return ns
        return None
    for route in (trial_steps, ode_steps) if hard else (separate_steps, ode_steps) if a.engine == 'separate' else (ode_steps, trial_steps, separate_steps):
        try:
            with limit(5):
                ns = route(p, a)
        except (TimeUp, Exception):
            ns = None
        if ns:
            return ns
    return None


def shifted(eq, y, x, d, a):
    """y' = G(x + y): u = x + y gives u' = 1 + G(u), which is separable."""
    if len(d['Y']) != 2 or d['ics']:
        return None
    try:
        G = sp.solve(eq, y.diff(x))
    except Exception:
        return None
    if len(G) != 1:
        return None
    G = G[0]
    u, U = sp.Symbol('u'), sp.Function('u')(x)
    H = sp.simplify(G.subs(y, u - x))
    if H.has(x) or not H.has(u):
        return None
    I = sp.integrate(1 / (1 + H), u)
    if I.has(sp.Integral):
        return None
    C1 = sp.Symbol('C1')
    us = sp.solve(sp.Eq(I, x + C1), u)
    if len(us) != 1:
        return None
    sol = sp.simplify(us[0] - x)
    if sp.checkodesol(eq, sp.Eq(y, sol))[0] is not True:
        return None
    theirs = [c for c in a.value.free_symbols if c.name.startswith('C')]     # the answer must be a general solution too
    if len(theirs) != 1 or sp.checkodesol(eq, sp.Eq(y, a.value))[0] is not True:
        return None
    name = d['f']
    return [node("Substitute $u = %s + %s$: then $u' = 1 + %s' = %s$, which is separable" % (L(x), name, name, L(1 + H))),
            node('Separate and integrate: $\\int %s\\,du = %s = %s + C_{1}$' % (L(1 / (1 + H)), L(I), L(x))),
            node('Solve for $u$: $u = %s$, so $%s = u - %s = %s$' % (L(us[0]), name, L(x), L(sol)))]


def agrees(mine, theirs):
    """Two lists of values (or tuples of values) hold the same items."""
    flat = lambda v: [tuple(z) if isinstance(z, (tuple, sp.Tuple)) else (z,) for z in v]
    A, B = flat(mine), flat(theirs)
    if len(A) != len(B):
        return False
    left = list(B)
    for t in A:
        k = next((i for i, u in enumerate(left) if len(u) == len(t) and all(same(p, q) or sp.simplify(p - q) == 0 for p, q in zip(t, u))), None)
        if k is None:
            return False
        left.pop(k)
    return True


def inequality(p, a):
    from .inequality import worked as steps
    return steps(p, a)


def multiple(p, a):
    from .regions import steps
    route = next((s.route for s in a.steps if getattr(s, 'route', None)), ())
    return steps(route, p)


ROUTES = {'integral': integral, 'indefinite': integral, 'derivative': derivative, 'limit': limit_steps,
          'solve': solve_checked, 'ode': ode_routes, 'odes': lambda p, a: systems(p, a), 'matrix': lambda p, a: matrix_steps(p, a),
          'taylor': lambda p, a: series('taylor_steps', p, a), 'sum': lambda p, a: series('sum_steps', p, a),
          'transform': lambda p, a: series('laplace_steps', p, a) if p.data.get('kind') == 'laplace' else definite('transform_steps', p, a), 'ilaplace': lambda p, a: series('ilaplace_steps', p, a),
          'factor': lambda p, a: algebra('factor_steps', p, a), 'expand': lambda p, a: algebra('expand_steps', p, a),
          'simplify': lambda p, a: algebra('simplify_steps', p, a), 'inequality': lambda p, a: inequality(p, a),
          'vector': lambda p, a: vectors(p, a), 'extrema': lambda p, a: extremes(p, a), 'converges': lambda p, a: own('converges', p, a), 'fourierseries': lambda p, a: own('fourierseries', p, a), 'powerseries': lambda p, a: own('powerseries', p, a), 'approx': lambda p, a: own('approx', p, a), 'series2': lambda p, a: own('series2', p, a), 'fouriervalue': lambda p, a: own('fouriervalue', p, a), 'diffs': lambda p, a: own('diffs', p, a), 'domains': lambda p, a: own('domains', p, a), 'monotone': lambda p, a: own('monotone', p, a), 'multiple': lambda p, a: multiple(p, a), 'region': lambda p, a: multiple(p, a)}


def own(name, p, a):
    from importlib import import_module
    return import_module('.types.' + name, __package__).steps(p, a)


def vectors(p, a):
    from .worked_vector import steps
    return steps(p, a)


def extremes(p, a):
    from .extrema import steps
    return steps(p, a)


def definite(name, p, a):
    from . import worked_definite
    return getattr(worked_definite, name)(p, a)


def algebra(name, p, a):
    from . import worked_algebra
    return getattr(worked_algebra, name)(p, a)


def series(name, p, a):
    from . import worked_series
    return getattr(worked_series, name)(p, a)


def systems(p, a):
    from .worked_odes import system_steps
    return system_steps(p, a)


def matrix_steps(p, a):
    from .worked_matrix import matrix_steps as m
    return m(p, a)


MISSING = {}        # why the last call gave no steps, for the tests: how long it took, and the time limit or the error


def worked(p, a, seconds=8):
    """Steps for the page, or [] when there is no route to show."""
    MISSING.clear()
    h = ROUTES.get(p.type)
    if h is None or a is None:
        return []
    if a.engine in ('exact', 'reduce'):           # these work their method again, which may take longer
        seconds = max(seconds, 25)
    if a.engine in extras.CONVERT:              # the value in SymPy's own functions, so the routes can compare
        try:
            from dataclasses import replace
            a = replace(a, value=to_sympy(a.value))
        except Exception:
            pass
    start = time.monotonic()
    try:
        with limit(seconds):
            ns = h(p, a)
    except TimeUp:
        MISSING.update(why='over the time limit of %g s' % seconds, after=round(time.monotonic() - start, 2))
        return []
    except Exception as e:
        MISSING.update(why='%s: %s' % (type(e).__name__, str(e)[:200]), after=round(time.monotonic() - start, 2))
        return []
    if not ns:
        MISSING.update(why='no route', after=round(time.monotonic() - start, 2))
    return cite(ns) if ns else []
