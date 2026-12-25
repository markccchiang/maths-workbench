"""The test of the topic pages' formulas must turn down wrong ones: signs, factors, order, missing conditions."""
import random
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gr.formulas import Wrong, test as check

GOOD = [('identity', 'div(curl(F)) = 0', None), ('identity', 'curl(grad(f)) = 0', None), ('identity', 'curl(f*F) = f*curl(F) + cross(grad(f), F)', None),
        ('identity', 'laplacian(f) = d(f,x,x) + d(f,y,y) + d(f,z,z)', None), ('identity', 'grad(1/norm(r)) = -r/norm(r)^3 for norm(r)>0', 'x=0,y=0,z=0'),
        ('identity', 'curl(cross(c, r)) = 2*c', None), ('value', 'int(exp(-a*x^2), x, -oo, oo) = sqrt(pi/a) for a>0', 'a=-1'),
        ('value', 'int(1/(a^2+x^2), x) = atan(x/a)/a for a>0', None), ('value', 'sum(q^k, k, 0, oo) = 1/(1-q) for 0<q<1', 'q=2'),
        ('integral', 'line(F, edge(S)) = surface(curl(F), S)', None), ('integral', 'surface(F, edge(V)) = volume(div(F), V)', None), ('integral', 'line(F, C) = overt(dot(F, rt))', None),
        ('integral', 'area(f, S) = overuv(f*norm(cross(ru, rv)))', None), ('rule', 'd(f,x,x)*d(f,y,y) - d(f,x,y)^2 < 0 => saddle', None), ('extremum', 'grad(f) = l*grad(g) with g = 0', None),
        ('coordinates', 'div(F) = d(r*F.r, r)/r + d(F.phi, phi)/r + d(F.z, z) in cylindrical', None), ('value', 'flux([x,y,z], x^2+y^2+z^2<a^2) = 4*pi*a^3 for a>0', None),
        ('value', "dsolve(y' = k*y, y(x)) = C1*exp(k*x) for k>0", None), ('value', "dsolve([x' = -y, y' = x], [x(t), y(t)], x(0)=1, y(0)=0) = [cos(t), sin(t)]", None)]
BAD = [('identity', 'curl(f*F) = f*curl(F) - cross(grad(f), F)', None), ('identity', 'curl(f*F) = f*curl(F) + cross(F, grad(f))', None), ('identity', 'div(curl(F)) = 1', None),
       ('identity', 'grad(1/norm(r)) = r/norm(r)^3 for norm(r)>0', None), ('identity', 'div(F) = d(F.x,x) + d(F.y,y) - d(F.z,z)', None), ('identity', 'div(F) = curl(F)', None),
       ('identity', 'div(f) = 0', None), ('identity', 'grad(f) = F', None), ('identity', 'div(curl(F)) = 0 for x>5', None), ('identity', 'div(curl(F)) = 0 for x>0', 'x=-1,y=0,z=0'),
       ('value', 'int(exp(-a*x^2), x, -oo, oo) = sqrt(pi/a)', None), ('value', 'int(exp(-a*x^2), x, -oo, oo) = sqrt(pi*a) for a>0', None),
       ('value', 'int(exp(-a*x^2), x, -oo, oo) = sqrt(pi/a) for a>1', 'a=1/2'), ('value', 'int(x^2, x) = x^3/3 + b', None), ('identity', 'f = g = h', None),
       ('integral', 'line(F, edge(S)) = -surface(curl(F), S)', None), ('integral', 'volume(1, V) = surface(r, edge(V))/2', None), ('integral', 'line(F, C) = overt(dot(F, rt)*norm(rt))', None),
       ('integral', 'line(F, edge(D)) = plane(d(F.y,x) + d(F.x,y), D)', None), ('integral', 'line(F, C) = surface(F, C)', None), ('integral', 'line(F, C) = 0', None),
       ('rule', 'd(f,x,x) > 0 => minimum', None), ('rule', 'd(f,x,x)*d(f,y,y) - d(f,x,y)^2 > 0 => minimum', None), ('rule', 'd(f,x,x)*d(f,y,y) + d(f,x,y)^2 > 0, d(f,x,x) > 0 => minimum', None),
       ('extremum', 'grad(f) = 0 with g = 0', None), ('extremum', 'grad(f) = l*grad(g)', None), ('extremum', 'f = 0', None), ('value', 'flux([x,y,z], x^2+y^2+z^2<a^2) = 3*pi*a^3 for a>0', None), ('value', "dsolve(y'' + y = 0, y(x)) = C1*cos(x)", None), ('value', "dsolve(y' = k*y, y(x)) = C1*exp(x) for k>0", None),
       ('value', "dsolve(y' = y, y(x), y(0)=2) = C1*exp(x)", None),
       ('coordinates', 'div(F) = d(F.r, r) + d(F.phi, phi)/r + d(F.z, z) in cylindrical', None), ('coordinates', 'grad(f) = [d(f,r), d(f,theta)/r, d(f,phi)/r] in spherical', None)]


def refused(f):
    try:
        check(*f)
        return False
    except Wrong:
        return True


def turned(kind, t):
    """The formula with each sign between terms of its right side changed, one at a time; for rules each condition turned round."""
    if kind == 'rule':
        for m in re.finditer(r' ([<>]) ', t):
            yield t[:m.start()] + (' > ' if m[1] == '<' else ' < ') + t[m.end():]
        return
    if kind == 'extremum':
        yield t.replace('l*grad(g)', 'l*grad(f)') if 'grad(g)' in t else t.replace('= 0', '= 1')
        return
    if kind == 'coordinates':
        body, _, where = t.rpartition(' in ')
        for m in re.finditer(r' ([+-]) ', body):
            yield '%s %s %s in %s' % (body[:m.start()], '-' if m[1] == '+' else '+', body[m.end():], where)
        return
    body, sep, when = t.partition(' for ')
    l, r = body.rsplit(' = ', 1)
    if 'dsolve(' in l and 'C1' in r:                         # C1 may have any sign: add what is no solution
        v = 't' if '(t)' in l else 'x'
        for q in ('%s^7/9', 'sin(5*%s)'):
            yield '%s = %s%s%s' % (l, r.replace('[', '[%s + ' % (q % v), 1) if r[0] == '[' else '%s + %s' % (r, q % v), sep, when)
        return
    if 'dsolve(' in l and r[0] == '[':
        a, b = r[1:-1].split(', ')
        yield from ('%s = [%s, %s]%s%s' % (l, u, v, sep, when) for u, v in (('-(%s)' % a, b), (a, '-(%s)' % b), (b, a)))
        return
    for m in re.finditer(r' ([+-]) ', r):
        yield '%s = %s %s %s%s%s' % (l, r[:m.start()], '-' if m[1] == '+' else '+', r[m.end():], sep, when)
    if r == '0':
        yield '%s = 1%s%s' % (l, sep, when)
    else:
        yield '%s = -(%s)%s%s' % (l, r, sep, when)


def test():
    for f in GOOD:
        check(*f)
    for f in BAD:
        assert refused(f), f
    print(len(GOOD), 'right formulas pass,', len(BAD), 'wrong ones do not')


def test_pages():
    """Every formula of the pages with a wrong sign put in is refused."""
    from gr.topics import formulas
    n = 0
    for k, t, fails in formulas():
        for w in turned(k, t):
            assert refused((k, w, None)), w
            n += 1
    assert n
    print(n, 'formulas of the pages with one sign or one part wrong are all refused')


def test_written():
    """The pages are up to date, everything on them still works, and every formula can be drawn."""
    import json
    import subprocess
    from gr import topics
    P, wrong = topics.build(lambda *a: None)
    assert not wrong, wrong
    assert topics.current(), 'web/topics.js is out of date. Run:  python -m gr.topics'
    cited = [p['id'] for p in topics.written() if re.search(r'"e":\s*"|\bentr(y|ies)\b', json.dumps(p))]
    assert not cited, 'the pages must not cite entries: %s' % cited
    T = [t for p in P for b in topics.blocks(p) for t in [b.get('tex')] + b.get('when', []) if t] + [t for p in P for q in topics.prose(p) for t in re.findall(r'\$([^$]+)\$', q)]
    js = "const k=require(process.argv[1]);for(const t of JSON.parse(require('fs').readFileSync(0,'utf8')))k.renderToString(t,{throwOnError:true,strict:false})"
    r = subprocess.run(['node', '-e', js, str(topics.ROOT / 'web/vendor/katex.min.js')], input=json.dumps(T), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]
    print(len(P), 'topic pages up to date,', len(T), 'formulas drawn')


def test_exercises():
    """The page accepts the right answers of the exercises, also written in another way, and no changed ones."""
    import json
    import subprocess
    import sympy as sp
    from gr import topics
    P = topics.written()
    A, n = [], 0
    for v in (v for p in P for s in p['sections'] for b in s['blocks'] if b['k'] == 'exercise' for v in b['versions']):
        n += 1
        if v.get('choices'):
            assert v['right'] in v['choices'], v
            continue
        assert all(q in ('theta', 'phi') or len(q) == 1 for q in v['letters']), v          # not the name of a function
        x = {q: sp.Symbol(q) for q in v['letters']}
        e = sp.sympify(v['right'], locals=x)
        E = list(e) if isinstance(e, (tuple, sp.Tuple)) else [e]
        say = lambda L: str(L if len(L) > 1 else L[0]).replace('**', '^')
        A += [(say([sp.factor(q) for q in E]), v, True), (say([sp.expand(q) for q in E]).replace('[', '(').replace(']', ')'), v, True)]
        k = next(i for i, q in enumerate(E) if q != 0)
        A += [(say(E[:k] + [w] + E[k + 1:]), v, False) for w in (-E[k], 2 * E[k], E[k] + sp.Rational(1, 50) * (x[v['letters'][0]] if x else 1))]
        if len(E) > 1:
            A.append((say(E[:-1]), v, None))
        if v.get('free'):
            A.append((say([E[0] + 7]), v, True))
        if not x:
            A.append((str(sp.N(E[0], 6)), v, True))
    K = lambda right, *letters: dict(right=right, letters=letters)
    A += [(t, K('2*x*y', 'x', 'y'), w) for t, w in (('2xy', True), ('2 x y', True), ('xy*2', True), ('(x+y)^2-x^2-y^2', True), ('2x+y', False), ('2*x*', None), ('2*q', None), ('', None), ('alert(1)', None))]
    A += [(t, K('3*pi/4'), w) for t, w in (('3π/4', True), ('.75 pi', True), ('2.356', True), ('2.4', False), ('pi', False), ('[1,2]', None))]
    A += [(t, K('49/3'), w) for t, w in (('2453/150', False), ('16.33', True), ('16.333', True), ('16.35', False), ('32.667/2', True))]
    A += [(t, K('2*(1 - (-1)**n)/(pi*n)', 'n'), w) for t, w in (('-2((-1)^n-1)/(n pi)', True), ('2*(1-cos(n*pi))/(pi*n)', True), ('4/(pi*n)', False), ('2/(pi*n)', False))]
    A += [(t, K('-sin(x)**2 + 1', 'x'), w) for t, w in (('cos(x)^2', True), ('cos^2(x)', True), ('1 − sin²(x)'.replace('²', '^2'), True), ('cos(x^2)', False), ('cos x', None))]
    js = "const a=require(process.argv[1]);for(const [t,v,w] of JSON.parse(require('fs').readFileSync(0,'utf8'))){const r=a.check(t,v.right,v.letters,v.free);if(r.ok!==w)console.log(JSON.stringify([t,v.right,w,r]))}"
    r = subprocess.run(['node', '-e', js, str(topics.ROOT / 'web/answer.js')], input=json.dumps(A), capture_output=True, text=True)
    assert r.returncode == 0 and not r.stdout, (r.stdout + r.stderr)[:900]
    print(n, 'exercise problems:', len(A), 'typed answers are judged as they should be')


def test_format():
    """Mistakes in the text of a page are found."""
    from gr.topics import Mistake, parse
    top = 'id: a\ntitle: A\ngroup: G\norder: 1\nshort: s\n\n## One\n'
    assert len(parse(top + 'text\nmore\n\n- a\n- b\n\nidentity: f = f\n  name: n\n')['sections'][0]['blocks']) == 3
    for t in (top.replace('id: a', 'id: A b'), top.replace('short: s\n', ''), top + 'identity: f = f\n', top + 'identity: f = f\n  nam: n\n', top + 'identity: f = f\n  name: n\ntext',
              top + 'example: diff(x^2, x)\n', top + 'exercise: diff({a}*x, x)\n  title: t\n  hint: h\n', top + 'exercise: diff({a}*x, x)\n  title: t\n  hint: h\n  with: a = 1..3\n', 'what: x\n' + top):
        try:
            parse(t)
        except Mistake:
            continue
        raise AssertionError(t)
    print('mistakes in the text of a page are found')


if __name__ == '__main__':
    test()
    test_format()
    test_exercises()
    test_pages()
    test_written()
