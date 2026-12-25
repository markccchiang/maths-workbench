"""Worked steps for systems of differential equations, from what gr/odesystem.py did."""
import sympy as sp

from .worked import L, node, same
from .worked_matrix import det_nodes, show


def column(v):
    return show(sp.Matrix(v))


def named(i, f, k=0):
    return f + "'" * k


def solution_list(d, value):
    x = d['x']
    return ',\\quad '.join('%s(%s) = %s' % (f, L(x), L(b)) for f, b in zip(d['fs'], value))


def conditions(d):
    return ',\\ '.join('%s(%s) = %s' % (named(i, d['fs'][i], k), L(a), L(v)) for i, k, a, v in d['ics'])


def state_names(d):
    return [sp.Symbol(f + "'" * k) for f, Ys in zip(d['fs'], d['Y']) for k in range(len(Ys) - 1)]


def fit_nodes(d, r, general):
    """The initial conditions as equations for the constants."""
    if not d['ics']:
        return []
    rows = [node("$%s(%s) = %s$ gives $%s = 0$" % (named(i, d['fs'][i], k), L(a), L(v), L(e))) for (i, k, a, v), e in zip(d['ics'], r['equations'])]
    return [node('Use the conditions $%s$ to find the constants: $%s$' % (conditions(d), ',\\ '.join('%s = %s' % (L(c), L(v)) for c, v in r['chosen'].items())), rows)]


def eigen_nodes(A, r, x, time):
    """Eigenvalues, eigenvectors and the solutions they give."""
    lam, ch = r['lam'], r['ch']
    ns, D = det_nodes(lam * sp.eye(A.rows) - A)
    F = sp.factor(ch)
    out = [node('The eigenvalues of $A$ solve $\\det(\\lambda I - A) = %s = 0$%s: $%s$' % (
        L(sp.expand(ch)), '' if F == sp.expand(ch) or F.is_Pow and F.base == lam else ', which is $%s = 0$' % L(F),
        ',\\ '.join('\\lambda = %s%s' % (L(b['value']) if b['real'] else L(b['re']) + ' \\pm ' + L(sp.I * b['im']) if b['re'] != 0 else '\\pm ' + L(sp.I * b['im']),
                                         '' if b['times'] == 1 else '\\ (\\text{%s})' % ('twice' if b['times'] == 2 else '%d times' % b['times'])) for b in r['blocks'])), ns)]
    for b in r['blocks']:
        z, t = b['value'], L(time)
        for c in b['chains']:
            sols = []
            if b['real']:
                lead = node('For $\\lambda = %s$, the equation $(A - \\lambda I)v = 0$ has the solution $v = %s$, which gives $e^{%s} v$' % (L(z), column(c[0]), L(z * time))
                            if z != 0 else 'For $\\lambda = 0$, the equation $Av = 0$ has the solution $v = %s$, which is a constant solution' % column(c[0]))
                for j in range(1, len(c)):
                    prev = 'v' if j == 1 else 'v_{%d}' % j
                    poly = ' + '.join(['v_{%d}' % (j + 1)] + [('%s' % t if i == 1 else '\\frac{%s^{%d}}{%s}' % (t, i, L(sp.factorial(i)))) + ' ' + ('v' if j + 1 - i == 1 else 'v_{%d}' % (j + 1 - i))
                                                              for i in range(1, j + 1)])
                    sols.append(node('There is no further eigenvector, so solve $(A - \\lambda I)v_{%d} = %s$: $v_{%d} = %s$, which gives $%s\\left(%s\\right)$' % (
                        j + 1, prev, j + 1, column(c[j]), '' if z == 0 else 'e^{%s}' % L(z * time), poly)))
                out += [lead] + sols
            else:
                out.append(node('For $\\lambda = %s$, the equation $(A - \\lambda I)v = 0$ has the complex solution $v = %s$. The real and the imaginary part of $e^{\\lambda %s} v$ are two real solutions, '
                                'because $e^{i\\beta %s} = \\cos \\beta %s + i \\sin \\beta %s$%s' % (
                                    L(z), column(c[0]), t, t, t, t, '' if len(c) == 1 else '; the generalized eigenvectors give more, with powers of $%s$' % t)))
        out[-1]['s'] = out[-1].get('s', []) + [node('Solution%s: $%s$' % ('' if len(b['solutions']) == 1 else 's', ',\\ '.join(column(s) for s in b['solutions'])))]
    return out


def linear_steps(p, a, r):
    d = p.data
    x, S = d['x'], state_names(d)
    ns = []
    higher = len(S) > len(d['fs'])
    z = show(sp.Matrix(S))
    g = '' if r['g'].is_zero_matrix else ' + ' + show(r['g'])
    ns.append(node('%srite the system with a matrix: $\\mathbf{z}\' = A\\mathbf{z}%s$ with $\\mathbf{z} = %s$ and $A = %s$' % (
        'Take the first derivatives as further unknowns and w' if higher else 'W', g, z, show(r['A']))))
    ns += eigen_nodes(r['A'], r, x, x)
    if r['trials']:
        kinds = []
        for E, w, N, more in r['trials']:
            head = '' if E == 0 else 'e^{%s}' % L(E * x)
            vec = lambda c: ' + '.join('%s_{%d}%s' % (c, k, '' if k == 0 else ' ' + L(x**k)) for k in range(N + 1))
            body = '(%s)\\cos %s + (%s)\\sin %s' % (vec('\\mathbf{u}'), L(w * x), vec('\\mathbf{v}'), L(w * x)) if w != 0 else vec('\\mathbf{u}')
            kinds.append('$%s%s$' % (head, '\\left(%s\\right)' % body if head and (N or w != 0) else body))
        raised = any(q[3] for q in r['trials'])
        ns.append(node('For the right side, try a solution of the same kind with unknown vectors: %s%s' % (
            ' plus '.join(kinds), '. The powers of $%s$ go further than on the right side, because its exponent is an eigenvalue' % L(x) if raised else '')))
        ns.append(node('Put it into the system and match the terms. This gives the particular solution $\\mathbf{z}_p = %s$' % show(r['zp'])))
    elif r['parts']:
        h, I = r['parts']
        ns.append(node('For the right side, vary the constants. With the solutions as the columns of $\\Phi$, $\\mathbf{z}_p = \\Phi \\int \\Phi^{-1} \\mathbf{g}\\,d%s$, where $\\Phi^{-1}\\mathbf{g} = %s$' % (L(x), show(h)), [
            node('Integrate each entry: $%s$' % show(I)), node('So $\\mathbf{z}_p = %s$' % show(r['zp']))]))
    ns.append(node('General solution: $%s$' % solution_list(d, r['general'])))
    ns += fit_nodes(d, r, r['general'])
    if d['ics']:
        ns.append(node('So $%s$' % solution_list(d, a.value)))
    return ns


def factor_steps(p, a, r):
    d, i = p.data, r['inner']
    x, u = d['x'], r['u']
    inner = dict(d, x=u, ics=[])
    ns = [node('Every coefficient has the factor $%s$. Take $s = \\int %s\\,d%s = %s$ as the new variable: since $\\frac{d}{d%s} = %s\\,\\frac{d}{ds}$, the factor cancels' % (
              L(r['factor']), L(r['factor']), L(x), L(r['s']), L(x), L(r['factor']))),
          node('What is left has constant coefficients: $\\frac{d\\mathbf{z}}{ds} = A\\mathbf{z}$ with $\\mathbf{z} = %s$ and $A = %s$' % (show(sp.Matrix(state_names(d))), show(i['A'])))]
    ns += eigen_nodes(i['A'], i, u, u)
    ns.append(node('Put back $s = %s$: $%s$' % (L(r['s']), solution_list(d, r['general']))))
    ns += fit_nodes(d, r, r['general'])
    if d['ics']:
        ns.append(node('So $%s$' % solution_list(d, a.value)))
    return ns


def chain_steps(p, a, r):
    from .worked import ode_routes
    from .types.ode import show as say
    d = p.data
    ns = []
    back = {k: sp.Symbol('C%d' % (j + 1)) for j, k in enumerate(r['last'])}
    for n, s in enumerate(r['steps']):
        f = d['fs'][s['i']]
        q = s['problem']
        before = [d['fs'][i] for i in s['before']]
        eq = '%s = %s' % tuple(L(e.xreplace({y: sp.Symbol(f + "'" * k) for k, y in enumerate(q.data['Y'])}).subs(back)) for e in (q.data['L'], q.data['R']))
        lead = ('The equation $%s$ holds no other unknown function, so it is solved first' % eq if n == 0 else
                'Put $%s$ into %s equation: $%s$' % (',\\ '.join('%s = %s' % (d['fs'][i], L(v.subs(back))) for i, v in s['before'].items()), 'the next' if len(d['fs']) > 2 else 'the other', eq))
        inner = ode_routes(q, s['answer']) or []
        ns.append(node(lead, inner if not s['before'] or not any(v.free_symbols & set(r['last']) for v in s['before'].values()) else []))
        ns.append(node('%s: $%s(%s) = %s$' % ('This gives' if not q.data['ics'] else 'With $%s$ this gives' % ',\\ '.join(
            '%s(%s) = %s' % (f + "'" * k, L(t), L(v)) for k, t, v in q.data['ics']), f, L(d['x']), L(s['value'].subs(back)))))
    ns.append(node('So $%s$' % solution_list(d, a.value)))
    return ns


def system_steps(p, a):
    from .odesystem import solve
    from .types.ode import constants
    from .types.odes import Checker
    r = solve(p, 5)
    mine, theirs = list(r['value']), list(a.value)
    C = constants(sp.Tuple(*mine))
    if len(mine) != len(theirs) or len(C) != len(constants(sp.Tuple(*theirs))):
        return None
    if not all(same(m, t, close=1e-13) or sp.simplify(m - t) == 0 for m, t in zip(mine, theirs)):
        if not C or Checker(p).check(a).level not in ('yes', 'twice'):       # another choice of the constants is the same solution
            return None
        ns = {'linear': linear_steps, 'common factor': factor_steps, 'one by one': chain_steps}[r['kind']](p, a, r)
        return ns + [node('With the constants named differently this is the answer above')]
    return {'linear': linear_steps, 'common factor': factor_steps, 'one by one': chain_steps}[r['kind']](p, a, r)
