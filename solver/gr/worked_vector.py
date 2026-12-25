"""Worked steps for vector calculus (gr/types/vector.py)."""
import sympy as sp

from .worked import L, node


def vec(F):
    return r'\left(%s\right)' % r',\ '.join(L(z) for z in F)


def d(x):
    return r'\frac{\partial}{\partial %s}' % L(x)


def box(e):
    return r'\left(%s\right)' % L(e)


def partials(f, xs, name='f', again=None):
    return [node(r'$\frac{\partial %s}{\partial %s} = %s = %s$' % (name, L(x), d(x) + box(f), L(sp.simplify(sp.diff(f, x))))) for x in xs]


def steps(p, a):
    q = p.data
    op, f, xs, v = q['op'], q['f'], q['xs'], a.value
    if 'inner' in q:
        return integral(p, a)
    from . import curves
    if op in curves.NOUN:
        return curves.steps(p, a, node)
    D = sp.diff
    if q.get('coords'):
        from . import curvilinear
        R = curvilinear.real(q['coords'], xs)                # roots such as sqrt(r^2) are simplified with r > 0
        back = {b: z for z, b in R.items()}
        inn = lambda e: [z.xreplace(R) for z in e] if isinstance(e, list) else e.xreplace(R)
        ns = curvilinear.steps(op, inn(f), inn(xs), q['coords'], v.xreplace(R), node)
        return ns + ([node(r'So the answer is $%s$' % vec(v))] if isinstance(v, sp.Tuple) else [])
    if op == 'grad':
        out = [node('The gradient holds the derivatives in each variable; the other variables count as constants', partials(f, xs))]
        if q.get('at'):
            out.append(node(r'Put in $%s = %s$' % (vec(xs), vec(q['at']))))
        return out + [node(r'So $\nabla f = %s$' % vec(v))]
    if op == 'div':
        return [node('The divergence is the sum of the derivatives of each component in its own variable',
                     [node(r'$%s = %s$' % (d(x) + box(g), L(sp.simplify(D(g, x))))) for g, x in zip(f, xs)]),
                node('Their sum is $%s$' % L(v))]
    if op == 'laplacian':
        return [node('The Laplacian is the sum of the second derivatives', [
            node(r'$\frac{\partial f}{\partial %s} = %s$, and $\frac{\partial^{2} f}{\partial %s^{2}} = %s$' % (L(x), L(sp.simplify(D(f, x))), L(x), L(sp.simplify(D(f, x, 2))))) for x in xs]),
            node('Their sum is $%s$' % L(v))]
    if op == 'curl':
        one = lambda i, j: r'$\frac{\partial F_{%s}}{\partial %s} - \frac{\partial F_{%s}}{\partial %s} = %s - %s = %s$' % (
            L(xs[j]), L(xs[i]), L(xs[i]), L(xs[j]), *(box(z) if z.is_Add or str(z).startswith('-') else L(z) for z in (sp.simplify(D(f[j], xs[i])), sp.simplify(D(f[i], xs[j])))), L(sp.simplify(D(f[j], xs[i]) - D(f[i], xs[j]))))
        if len(xs) == 2:
            return [node('In the plane the curl is one number at each point: ' + one(0, 1))]
        return [node('The curl has three components', [node(one(1, 2)), node(one(2, 0)), node(one(0, 1))]), node(r'So $\nabla\times\mathbf{F} = %s$' % vec(v))]
    if op == 'jacobian':
        return [node('Row $i$ holds the derivatives of component $i$ in each variable', [
            node(r'Row %d, from $%s$: $%s$' % (i + 1, L(g), r',\quad '.join(L(sp.simplify(D(g, x))) for x in xs))) for i, g in enumerate(f)]),
            node('So the matrix is $%s$' % L(v)) ] + ([node('Its determinant is $%s$' % L(sp.simplify(sp.Matrix(v).det())))] if len(f) == len(xs) else [])
    if op == 'hessian':
        return [node('First derivatives', partials(f, xs)),
                node('Second derivatives', [node(r'$\frac{\partial^{2} f}{%s} = %s$' % (r'\partial %s^{2}' % L(x) if x == y else r'\partial %s\, \partial %s' % (L(x), L(y)), L(v[i, j])))
                                            for i, x in enumerate(xs) for j, y in enumerate(xs) if i <= j]),
                node('The order of the variables does not matter, so the matrix is symmetric: $%s$' % L(v))]
    if op == 'directional':
        n = sp.sqrt(sum(z**2 for z in q['dir']))
        u = [sp.simplify(z / n) for z in q['dir']]
        G = [sp.simplify(D(f, x)) for x in xs]
        out = [node('The gradient', partials(f, xs))]
        if q['at']:
            G = [sp.simplify(g.subs(dict(zip(xs, q['at'])), simultaneous=True)) for g in G]
            out.append(node(r'At $%s$ it is $\nabla f = %s$' % (vec(q['at']), vec(G))))
        out.append(node(r'The direction as a vector of length 1: $\mathbf{u} = %s$' % vec(u) if sp.simplify(n - 1) != 0 else r'The direction $\mathbf{u} = %s$ has length 1 already' % vec(u)))
        return out + [node(r'$\nabla f \cdot \mathbf{u} = %s = %s$' % (' + '.join(r'%s \cdot %s' % (box(g), box(z)) for g, z in zip(G, u)), L(v)))]
    if op == 'potential':
        from .engines.vector import potential
        R = {x: sp.Dummy(x.name, real=True) for x in xs}
        back = {b: z for z, b in R.items()}
        mine, log = potential([g.xreplace(R) for g in f], list(R.values()))
        mine = mine.xreplace(back)
        log = [tuple(z.xreplace(back) for z in row) for row in log] if isinstance(log, list) else log
        if mine == sp.EmptySet:
            i, j, c = log
            return [node(r'If $\nabla\varphi = \mathbf{F}$, then $\frac{\partial F_{%s}}{\partial %s}$ and $\frac{\partial F_{%s}}{\partial %s}$ are both $\frac{\partial^{2}\varphi}{\partial %s\, \partial %s}$, so they must be equal' % (
                L(xs[j]), L(xs[i]), L(xs[i]), L(xs[j]), L(xs[i]), L(xs[j]))),
                node('Here they are $%s$ and $%s$, which differ. So there is no potential' % (L(sp.simplify(D(f[j], xs[i]))), L(sp.simplify(D(f[i], xs[j])))))]
        if sp.simplify(mine - v) != 0:
            return []
        out = [node(r'The derivatives that must agree do agree: $%s$' % r',\quad '.join(
            r'\frac{\partial F_{%s}}{\partial %s} = \frac{\partial F_{%s}}{\partial %s} = %s' % (L(xs[j]), L(xs[i]), L(xs[i]), L(xs[j]), L(sp.simplify(D(f[j], xs[i]))))
            for i in range(len(xs)) for j in range(i + 1, len(xs))))]
        for k, (x, g, phi, need, part) in enumerate(log):
            if k == 0:
                out.append(node(r'Integrate the first component in $%s$: $\varphi = \int %s \, d%s = %s + g(%s)$' % (L(x), L(g), L(x), L(part), ', '.join(L(z) for z in xs[1:]))))
            elif need == 0:
                out.append(node(r'The derivative of this in $%s$ is $%s$, which is component %d already, so nothing is added' % (L(x), L(g), k + 1)))
            else:
                out.append(node(r'The derivative in $%s$ must be $%s$. The part found so far gives $%s$, so $%s$ is missing; integrated in $%s$ it adds $%s$' % (
                    L(x), L(g), L(sp.simplify(sp.diff(phi, x))), L(need), L(x), L(part))))
        return out + [node(r'So $\varphi = %s$, and any constant may be added' % L(v))]
    return []


def integral(p, a):
    from . import worked
    q = p.data
    op, f, xs, inner = q['op'], q['f'], q['xs'], q['inner']
    field = isinstance(f, list)
    out = []
    D = sp.diff
    if op == 'line' or q.get('edge') and q.get('curve'):
        s = q['lims'][0][0]
        C = q['curve']
        on = dict(zip(xs, C))
        T = [sp.simplify(D(z, s)) for z in C]
        if q.get('edge'):
            out.append(node(r'The field has no value at a point inside, so Green\'s theorem cannot be used. Follow the edge: $\mathbf{r}(%s) = %s$'.replace("\\'", "'") % (L(s), vec(C))))
        out.append(node(r"The curve is $\mathbf{r}(%s) = %s$, so $\mathbf{r}'(%s) = %s$" % (L(s), vec(C), L(s), vec(T))))
        if field:
            out.append(node(r'On the curve the field is $%s$' % vec([sp.simplify(z.subs(on, simultaneous=True)) for z in f])))
            if op == 'flux':
                out.append(node(r"Turn $\mathbf{r}'$ by a right angle to get the normal that points outwards, $%s$, and multiply: $%s$" % (vec([sp.simplify(z) for z in q['edge']]), L(q['G']))))
            else:
                out.append(node(r"The product $\mathbf{F} \cdot \mathbf{r}'$ is $%s$" % L(q['G'])))
        else:
            out.append(node(r"The length element is $ds = \left|\mathbf{r}'\right| d%s = %s \, d%s$" % (L(s), L(sp.simplify(sp.sqrt(sum(z**2 for z in T)))), L(s))))
            if f != 1:
                out.append(node(r'On the curve the function is $%s$, so the integrand is $%s$' % (L(sp.simplify(f.subs(on, simultaneous=True))), L(q['G']))))
    elif op == 'surface' or q.get('edge'):
        U, C, N = q['params'], q['surface'], q['normal']
        on = {x: z for x, z in zip(xs, C) if x != z}
        if q.get('edge'):
            out.append(node("The field has no value at a point inside, so Gauss's theorem cannot be used. Integrate over the sphere itself, $%s = %s$" % (vec(xs), vec(C))))
        if q.get('graph'):
            g = C[xs.index(q['graph'])]
            out.append(node(r'The surface is $%s = %s$, with $%s$' % (L(q['graph']), L(g), r',\ '.join(r'\frac{\partial %s}{\partial %s} = %s' % (L(q['graph']), L(u), L(sp.simplify(D(g, u)))) for u in U))))
        else:
            out.append(node(r'The derivatives of $\mathbf{r}(%s) = %s$ are $%s$' % (', '.join(L(u) for u in U), vec(C), r',\quad '.join(r'\mathbf{r}_{%s} = %s' % (L(u), vec([sp.simplify(D(z, u)) for z in C])) for u in U))))
        out.append(node(r'The vector at right angles to the surface is $\mathbf{N} = %s$' % vec(N)))
        if field:
            out.append(node(r'On the surface $\mathbf{F} \cdot \mathbf{N} = %s$' % L(q['G'])))
        else:
            W = sp.simplify(sp.sqrt(sp.factor(sum(z**2 for z in N))))
            out.append(node(r'The area element is $dS = \left|\mathbf{N}\right| d%s\, d%s$ with $\left|\mathbf{N}\right| = %s$' % (L(U[0]), L(U[1]), L(W)) + ('' if f == 1 else ', so the integrand is $%s$' % L(q['G']))))
    elif op == 'flux':
        out.append(node(("Gauss's theorem (the divergence theorem): the flux out through the surface is the integral of the divergence over the inside" if len(xs) == 3 else
                         "Green's theorem in its flux form: the flux out through the edge is the integral of the divergence over the inside")))
        out.append(node(r'$\nabla\cdot\mathbf{F} = %s = %s$' % (' + '.join(box(sp.simplify(D(g, x))) for g, x in zip(f, xs)), L(q['G']))))
    else:
        out.append(node(r"Green's theorem: $\oint_{\partial D} P\,dx + Q\,dy = \iint_{D} \left(\frac{\partial Q}{\partial x} - \frac{\partial P}{\partial y}\right) dA$"))
        out.append(node(r'$\frac{\partial Q}{\partial x} - \frac{\partial P}{\partial y} = %s - %s = %s$' % (box(sp.simplify(D(f[1], xs[0]))), box(sp.simplify(D(f[0], xs[1]))), L(q['G']))))
    if q['G'] == 0:
        return out + [node('So the integral is $0$')]
    more = worked.worked(inner, a, seconds=6)
    shown = inner.latex()
    return out + [node(r'It remains to work out $%s = %s$' % (shown, L(a.value)), more)]
