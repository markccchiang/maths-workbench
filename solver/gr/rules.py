"""Tests for rules about any function (the pages' `functions:` lines):

    functions: int(f(x)*d(g(x), x), x, a, b) = f(b)*g(b) - f(a)*g(a) - int(d(f(x), x)*g(x), x, a, b)
    functions: int(f(x), x, -a, a) = 0 for f odd

f, g, h are random smooth functions, of one or more variables, each with the same number everywhere. a, b, c, p, k are random numbers with
0 < a < b < c, and so is x where it is not a variable of integration. int(e, x, from, to) is added up by Gauss's rule on pieces, d(e, x) is a difference quotient, sum(e, n, from, to) is a sum.
laplace(e, t, s) is the integral of e e^(-s t) over (0, 60), by Gauss's rule on pieces; s is a random number with s > c + 1, so that with e^(a t), e^(b t)
or e^(c t) in e what is left beyond 60 is below e^(-55).
"for" may say: f even, f odd, f period p, or a comparison of numbers, as  a > 0. The text of a page has to say how smooth the functions must be.
"""
import ast
import math
import random

from .formulas import Wrong, sides
from .theorems import nodes

KNOWN = {n: getattr(math, n) for n in ('sin', 'cos', 'tan', 'exp', 'log', 'sqrt', 'atan', 'sinh', 'cosh')}
FREE = 'fgh'
NUMBERS = 'abckpxs'
NAMES = {'pi': r'\pi', 'theta': r'\theta', 'phi': r'\phi', 'rho': r'\rho'}
H = 1e-3


class Make:
    """One choice of the functions and numbers."""

    def __init__(s, seed, tags):
        s.rng, s.f, s.tags = random.Random(seed), {}, tags
        q = sorted(s.rng.uniform(.3, 2.2) for _ in range(3))
        s.num = dict(a=q[0], b=q[1] + .15, c=q[2] + .3, x=s.rng.uniform(.4, 2.4), k=s.rng.uniform(.5, 2), p=s.rng.uniform(1, 2), pi=math.pi, e=math.e)
        s.num['s'] = s.num['c'] + 1 + s.rng.uniform(.1, 1)

    def function(s, name, n):
        if (name, n) not in s.f:
            r = lambda a=.3, b=1.3: s.rng.uniform(a, b) * s.rng.choice((1, -1))
            A = [([r() for _ in range(n)], r(0, 3), r()) for _ in range(3)]
            c, q = r(), [r(.1, .4) for _ in range(n)]
            f = lambda *x: c + sum(w * math.sin(sum(a * t for a, t in zip(u, x)) + v) for u, v, w in A) + sum(a * t * t for a, t in zip(q, x))
            tag = s.tags.get(name)
            if tag and n != 1:
                raise Wrong('even, odd and period are for functions of one variable')
            s.f[name, n] = f if not tag else (lambda x: f(x * x)) if tag == 'even' else (lambda x: x * f(x * x)) if tag == 'odd' else \
                (lambda x: f(math.sin(2 * math.pi * x / s.num[tag]) + math.cos(4 * math.pi * x / s.num[tag]) / 2))
        return s.f[name, n]

    def value(s, n, at):
        go = lambda m: s.value(m, at)
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            if n.id in at:
                return at[n.id]
            if n.id in s.num:
                return s.num[n.id]
            raise Wrong('%s is not known here' % n.id)
        if isinstance(n, ast.UnaryOp):
            return -go(n.operand)
        if isinstance(n, ast.BinOp):
            a, b = go(n.left), go(n.right)
            return {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b, ast.Div: lambda: a / b, ast.Pow: lambda: a**b}[type(n.op)]()
        name, A = n.func.id, n.args
        if name in KNOWN:
            return KNOWN[name](go(A[0]))
        if name in FREE:
            return s.function(name, len(A))(*[go(q) for q in A])
        if name == 'abs':
            return abs(go(A[0]))
        x = A[1].id
        if name == 'd':
            f = lambda t: s.value(A[0], {**at, x: t})
            t = at[x] if x in at else s.num[x]
            return (8 * (f(t + H) - f(t - H)) - f(t + 2 * H) + f(t - 2 * H)) / (12 * H)
        if name == 'laplace':
            v, out = go(A[2]), 0.0
            for j in range(120):
                for z, w in nodes():
                    t = (j + z) / 2
                    out += w / 2 * math.exp(-v * t) * s.value(A[0], {**at, x: t})
            return out
        lo, hi = go(A[2]), go(A[3])
        if name == 'sum':
            return sum(s.value(A[0], {**at, x: k}) for k in range(int(lo), int(hi) + 1))
        # the ends may be square roots, as in a disc: t = lo + (hi - lo) (1 - cos u)/2 takes them away
        m, out = 4, 0.0
        for j in range(m):
            for z, w in nodes():
                u = math.pi * (j + z) / m
                out += w * math.pi / m * math.sin(u) / 2 * s.value(A[0], {**at, x: lo + (hi - lo) * (1 - math.cos(u)) / 2})
        return out * (hi - lo)


def tex(n, least=0):
    """LaTeX, with brackets when it binds more loosely than `least`: 1 sum, 2 product, 3 power, 4 atom."""
    def bare(n):
        if isinstance(n, ast.Constant):
            return str(n.value), 4
        if isinstance(n, ast.Name):
            return NAMES.get(n.id, n.id), 4
        if isinstance(n, ast.UnaryOp):
            return '-' + tex(n.operand, 2), 1
        if isinstance(n, ast.BinOp):
            if isinstance(n.op, (ast.Add, ast.Sub)):
                plus = isinstance(n.op, ast.Add)
                return '%s %s %s' % (tex(n.left, 1), '+' if plus else '-', tex(n.right, 1 if plus else 2)), 1
            if isinstance(n.op, ast.Mult):
                r = tex(n.right, 2)
                return tex(n.left, 2) + ('' if r.startswith(r'\left(') and not isinstance(n.left, ast.Call) else r'\,') + r, 2
            if isinstance(n.op, ast.Div):
                return r'\frac{%s}{%s}' % (tex(n.left), tex(n.right)), 3
            if isinstance(n.left, ast.Call) and n.left.func.id in KNOWN and n.left.func.id not in ('sqrt', 'exp'):
                return r'\%s^{%s} %s' % (n.left.func.id, tex(n.right), tex(n.left.args[0], 4)), 3
            return '%s^{%s}' % (tex(n.left, 4), tex(n.right)), 3
        name, A = n.func.id, n.args
        if name == 'sqrt':
            return r'\sqrt{%s}' % tex(A[0]), 4
        if name == 'exp':
            return 'e^{%s}' % tex(A[0]), 3
        if name == 'abs':
            return r'\left|%s\right|' % tex(A[0]), 4
        if name in KNOWN:
            return r'\%s %s' % ({'log': 'ln', 'atan': 'arctan'}.get(name, name), tex(A[0], 4)), 3
        if name in FREE:
            return '%s(%s)' % (name, r',\, '.join(tex(q) for q in A)), 4
        x = tex(A[1])
        if name == 'd':
            q = A[0]
            if isinstance(q, ast.Call) and q.func.id in FREE and len(q.args) == 1 and isinstance(q.args[0], ast.Name):
                return "%s'(%s)" % (q.func.id, tex(q.args[0])), 4
            if isinstance(q, ast.Call) and q.func.id == 'd' and isinstance(q.args[0], ast.Call) and q.args[0].func.id in FREE and len(q.args[0].args) == 1:
                return "%s''(%s)" % (q.args[0].func.id, tex(q.args[0].args[0])), 4
            many = isinstance(q, ast.Call) and q.func.id in FREE and len(q.args) > 1
            return (r'\frac{\partial}{\partial %s} ' if many else r'\frac{d}{d%s} ') % x + tex(q, 2), 2
        if name == 'sum':
            return r'\sum_{%s=%s}^{%s} %s' % (x, tex(A[2]), tex(A[3]), tex(A[0], 2)), 2
        if name == 'laplace':
            return r'\mathcal{L}\left[%s\right](%s)' % (tex(A[0]), tex(A[2])), 4
        return r'\int_{%s}^{%s} %s\, d%s' % (tex(A[2]), tex(A[3]), tex(A[0], 2), x), 2
    s, level = bare(n)
    return s if level >= least else r'\left(%s\right)' % s


def allowed(n, text, own=()):
    """Only what value() knows."""
    if isinstance(n, ast.Constant) and isinstance(n.value, int) or isinstance(n, ast.Name) and (n.id in own or n.id in NUMBERS or n.id in ('pi', 'e')):
        return
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
        return allowed(n.operand, text, own)
    if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
        return allowed(n.left, text, own) or allowed(n.right, text, own)
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
        f, k = n.func.id, len(n.args)
        if f in KNOWN and k == 1 or f == 'abs' and k == 1 or f in FREE and k:
            return [allowed(q, text, own) for q in n.args] and None
        if f == 'd' and k == 2 and isinstance(n.args[1], ast.Name):
            return allowed(n.args[0], text, own) or allowed(n.args[1], text, own)
        if f == 'laplace' and k == 3 and isinstance(n.args[1], ast.Name):
            return allowed(n.args[0], text, (*own, n.args[1].id)) or allowed(n.args[2], text, own)
        if f in ('int', 'sum') and k == 4 and isinstance(n.args[1], ast.Name):
            return allowed(n.args[0], text, (*own, n.args[1].id)) or allowed(n.args[2], text, own) or allowed(n.args[3], text, own)
    raise Wrong('%s cannot be used in  %s' % (ast.unparse(n), text))


def test(text, fails=None, seed=1, tries=6):
    body, _, when = text.partition(' for ')
    l, r, _ = sides(body)
    L, R = (ast.parse(q.strip().replace('^', '**'), mode='eval').body for q in (l, r))
    for q in (L, R):
        allowed(q, text)
    tags, shown = {}, []
    for w in filter(None, (w.strip() for w in when.split(','))):
        q = w.split()
        if len(q) == 2 and q[0] in FREE and q[1] in ('even', 'odd'):
            tags[q[0]] = q[1]
            shown.append(r'%s \text{ %s}' % (q[0], q[1]))
        elif len(q) == 3 and q[0] in FREE and q[1] == 'period' and q[2] in NUMBERS:
            tags[q[0]] = q[2]
            shown.append(r'%s \text{ with period } %s' % (q[0], q[2]))
        else:
            raise Wrong('expected  f even, f odd or f period p, not  %s' % w)
    if fails:
        raise Wrong('a place where it fails is not used for rules about functions:  %s' % text)

    def off(tags):
        worst = 0
        for k in range(tries):
            m = Make('%s %d' % (seed, k), tags)
            a, b = m.value(L, {}), m.value(R, {})
            worst = max(worst, abs(a - b) / (1 + abs(a) + abs(b)))
        return worst
    if not off(tags) < 1e-7:
        raise Wrong('the two sides differ by %.2g:  %s' % (off(tags), text))
    for f in tags:
        if off({k: v for k, v in tags.items() if k != f}) < 1e-7:
            raise Wrong('it holds without the condition on %s:  %s' % (f, text))
    return '%s = %s' % (tex(L), tex(R)), shown
