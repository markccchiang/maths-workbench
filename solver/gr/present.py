"""Prepare a result for the page: a tidier formula (checked again), and plain data to send."""
import re

import mpmath as mp
import sympy as sp

from . import extras
from . import fns as F
from .clock import TimeUp, limit
from .fns import to_sympy
from .problem import TYPES, Answer
from .repair import MENDED
from .solve import PARTLY

TEX = dict(ln_notation=True, inv_trig_style='full')
NAMES = {'sympy': 'SymPy', 'maxima': 'Maxima', 'trial': 'a trial solution (undetermined coefficients)',
         'system': 'the solver\'s own method for systems of differential equations',
         'roots': 'a search for every real solution, matched with formulas',
         'signs': 'the solver\'s own method, by signs between the points where the sides are equal',
         'separate': 'standard methods for nonlinear equations', 'exact': 'an exact equation, or one made exact by an integrating factor', 'reduce': "y' = p(y), which lowers the order",
         'critical': 'the points where all derivatives are 0, and Lagrange\'s method where a condition holds with =',
         'vector': 'the definition, with SymPy\'s derivatives',
         'layers': 'ordinary rules, one integral at a time from the inside out',
         'turned': 'the solver\'s own method for integrals in several variables',
         'closed': 'the solver\'s own method for this kind of problem'}
NAMES.update(extras.NAMES)
PREFERRED = {'separate', 'system'} | extras.PREFERRED        # rather these, of answers of the same length


def weight(e):
    """Smaller is easier to read."""
    n = e.count_ops() + 2 * len(e.atoms(sp.Function)) + 12 * len(e.atoms(sp.Sum, sp.Product, sp.Piecewise, sp.floor, sp.atan2)) + 6 * e.count(sp.I)
    rare = (F.Hyp11, F.Hyp21, F.HypU, F.HypPFQ, F.WhitM, F.WhitW, F.ParD, F.DoubleFact, sp.hyper, sp.meijerg, F.LegP, F.LegQ, sp.lerchphi)
    n += 8 * len(e.atoms(*rare)) + sum(len(str(r.p)) + len(str(r.q)) for r in e.atoms(sp.Rational)) / 4
    # ln(2^(5 + 3 sqrt 5)) is harder to read than (5 + 3 sqrt 5) ln 2
    n += 15 * sum(1 for t in e.atoms(sp.log) if not t.args[0].free_symbols and any(not q.exp.is_Rational for q in t.args[0].atoms(sp.Pow)))
    return n


def limited(a, p):
    """Does an antiderivative hold only on part of the range where the integrand is real? Does a transform hold only for some
    values of its variable, such as k < 1, that the problem did not ask for?"""
    import random
    from .numeric import CannotEvaluate, cond, value
    from .sample import spread_values
    if p is not None and p.type == 'transform':
        k = p.data['s']
        return any(k in c.free_symbols and c not in p.conditions for c in a.conditions)
    if p is None or p.type != 'indefinite':
        return False
    x = p.data['x']
    cs = [c for c in a.conditions if x in c.free_symbols]
    if not cs:
        return False
    rng = random.Random(11)
    try:
        tests = [cond(c) for c in cs]
        for i in range(60):
            v = spread_values(p.letters + [x], p.conditions + p.assumed, rng, {s for s in p.letters if s.is_integer}, i)
            if v is None:
                return True
            if i % 2:
                v[x] = -v[x]
            n = {k: mp.mpf(int(z.p)) / int(z.q) for k, z in v.items()}
            if all(t(n) for t in tests):
                continue
            try:
                y = value(p.data['f'], n)
            except (CannotEvaluate, ValueError, TypeError, ZeroDivisionError):
                continue
            if mp.isfinite(y) and abs(mp.im(y)) < mp.mpf('1e-10') * (1 + abs(y)):
                return True
        return False
    except Exception:
        return True


def cost(a, kind=None, p=None):
    """Which of several checked answers to show: short ones, and rather one from a preferred engine, or that comes with its steps.
    For expand the fullest expansion, and for factor the most factors. With the problem p, an antiderivative that holds
    only on part of the range comes after the ones that hold everywhere."""
    if p is not None and 'inner' in p.data:
        p = p.data['inner']
        kind = p.type
    if kind == 'expand':
        return -weight(a.value)
    if kind == 'factor':
        return -len(sp.Mul.make_args(a.value)) + weight(a.value) / 1000
    if kind == 'inequality':
        return 0 if a.engine == 'signs' else 1
    if kind in ('multiple', 'region'):                      # the same value by several routes: the one with the simplest results on the way
        return weight(a.value) + effort(a.steps[0].route if a.steps else ()) / 2
    if kind == 'simplify' and uncancelled(a.value):
        return weight(a.value) + 1000
    if kind == 'solve' and any(s.is_integer and s not in p.letters for s in a.value.free_symbols):      # all of the solutions, not the first few
        return weight(a.value) - 1000
    if p is not None and p.type == 'transform' and a.value.has(sp.meijerg):      # a Meijer G function says little: formulas in pieces first
        return weight(a.value) + 40 + (PARTLY if limited(a, p) else 0)
    return (500 if kind == 'solve' and a.value.has(sp.Float) else 0) + weight(a.value) - (25 if a.engine in PREFERRED else 0) + (PARTLY if limited(a, p) else 0) + (400 if isinstance(a.value, sp.Eq) else 0)


def effort(route):
    """How hard a route for a double integral is to follow: the results on the way, and a little for changing the region."""
    return sum(effort(r['route']) if r['do'] == 'part' else weight(r['value']) if r['do'] == 'int' else 5 if r['do'] in ('turn', 'polar', 'change') else 0 for r in route)


def uncancelled(v):
    """A fraction of polynomials whose top and bottom still share a factor: not yet simplified."""
    try:
        if not v.free_symbols or not v.is_rational_function(*v.free_symbols):
            return False
        num, den = sp.fraction(sp.together(v))
        return den != 1 and not sp.gcd(num, den).is_number
    except (sp.PolynomialError, TypeError, ValueError, AttributeError):    # a Tuple of equations (a line) is no fraction
        return False


KEEP = ('factor', 'expand', 'taylor', 'solve', 'matrix', 'odes', 'inequality', 'vector', 'extrema', 'converges', 'fourierseries', 'powerseries', 'approx', 'series2', 'fouriervalue', 'diffs', 'domains', 'monotone')     # the form is the answer: no tidying


CONSTANTS = {'pi': sp.pi, 'e': sp.E, 'euler': sp.EulerGamma, 'catalan': sp.Catalan}


BASIS = [sp.Integer(1), sp.pi, sp.pi**2, sp.pi**3, sp.E, sp.log(2), sp.log(3), sp.EulerGamma, sp.Catalan, sp.zeta(3), sp.log(2)**2,
         sp.pi * sp.log(2), sp.sqrt(2), sp.sqrt(3), sp.pi * sp.sqrt(3), sp.sqrt(sp.pi)]
SYMPY_SPECIAL = (sp.zeta, sp.polygamma, sp.beta, sp.polylog, sp.lerchphi, sp.dirichlet_eta)


def closed(v):
    """A short exact form of the real number v (an mpf at 90 digits), as an integer relation with BASIS, or None.
    It must agree to 75 digits."""
    with mp.workdps(90):
        vals = [mp.mpf(str(sp.N(b, 95))) for b in BASIS]
        rel = mp.pslq([v] + vals, maxcoeff=2000, maxsteps=20000)
        if not rel or rel[0] == 0:
            return None
        g = -sum(sp.Integer(c) * b for c, b in zip(rel[1:], BASIS)) / rel[0]
        if abs(mp.mpf(str(sp.N(g, 95))) - v) > mp.mpf(10)**-75 * max(1, abs(v)) or sp.count_ops(g) > 12:
            return None
        return g


def named(e):
    """Special functions at plain numbers, such as Psi(3, 4; 1) = 1 or polygamma(1, 1/4) = pi^2 + 8G, written as the
    numbers they are. A value is replaced only when a short form agrees with it to 75 digits; the result is checked
    again in tidy()."""
    e = e.replace(lambda t: isinstance(t, sp.zeta) and len(t.args) == 2 and t.args[1] == sp.Rational(1, 2),
                  lambda t: (2**t.args[0] - 1) * sp.zeta(t.args[0]))          # Hurwitz zeta at 1/2, exactly
    ours = tuple(c for c in (getattr(F, n, None) for n in F.MP) if isinstance(c, type) and issubclass(c, sp.Function))
    swap = {}
    for t in e.atoms(*(ours + SYMPY_SPECIAL)):
        if t.free_symbols:
            continue
        try:
            with mp.workdps(90):
                if isinstance(t, SYMPY_SPECIAL):
                    v = mp.mpmathify(str(sp.N(t, 95)).replace('*I', 'j').replace(' ', ''))
                else:
                    from .numeric import value
                    v = value(t)
                if isinstance(v, mp.mpc) and abs(v.imag) > 1e-80 * abs(v):
                    continue
                g = closed(mp.re(v))
                if g is not None:
                    swap[t] = g
        except Exception:
            continue
    return e.xreplace(swap) if swap else e


def plainer(e):
    """Candidates for a nicer form, from mild to strong."""
    e = e.replace(lambda t: isinstance(t, (F.Bern, F.Euler)) and t.args[0].is_Integer and 0 <= t.args[0] < 60,
                  lambda t: (sp.bernoulli if isinstance(t, F.Bern) else sp.euler)(t.args[0]))
    e = e.replace(lambda t: isinstance(t, F.DoubleFact) and t.args[0].is_Integer and -1 <= t.args[0] < 60, lambda t: sp.factorial2(t.args[0]))
    e = e.replace(lambda t: isinstance(t, (F.LegP, F.LegQ)) and t.args[:2] == (0, 0) and isinstance(t, F.LegP), lambda t: sp.Integer(1))
    e = e.replace(lambda t: isinstance(t, F.ParD) and t.args[0].is_Integer and 0 <= t.args[0] < 20,
                  lambda t: 2**(-t.args[0] / 2) * sp.exp(-t.args[1]**2 / 4) * sp.hermite(t.args[0], t.args[1] / sp.sqrt(2)))
    yield e
    n = named(e)
    if n != e:
        yield n
        yield sp.simplify(n)
    for h in (lambda z: z.doit(), lambda z: sp.simplify(z.replace(sp.beta, lambda a, b: sp.gamma(a) * sp.gamma(b) / sp.gamma(a + b))),
              lambda z: sp.simplify(sp.hyperexpand(to_sympy(z))), lambda z: sp.simplify(sp.expand_func(to_sympy(z))),
              lambda z: sp.factor(sp.simplify(z)), lambda z: sp.radsimp(sp.simplify(z)), lambda z: sp.simplify(z.rewrite(sp.cos)),
              lambda z: sp.simplify(sp.re(z.expand(complex=True))) if z.has(sp.I) else None,
              lambda z: sp.factor(sp.together(sp.expand_complex(z))) if z.has(sp.I) else None):
        try:
            with limit(2.5):
                r = h(e)
            if r is not None and not r.has(sp.nan, sp.zoo, sp.oo):
                yield r
        except TimeUp:
            continue
        except Exception:
            continue


def tidy(ans, checker):
    """The simplest form, see tidier. A solution of a differential equation is also written for the side on which it starts, before and after."""
    if isinstance(ans.value, sp.Tuple) and ans.value and all(isinstance(e, sp.Eq) for e in ans.value):
        return ans                                    # a line in space, already in its symmetric form (gr/tangents.py)
    if isinstance(ans.value, sp.Eq):
        return tidy_implicit(ans, checker)
    return own_side(tidier(own_side(ans, checker), checker), checker)


def tidy_implicit(ans, checker):
    """F(x, y) = C: the shortest of a few forms of F that still passes the check (a constant factor of F goes into C)."""
    e = ans.value
    F, R = e.lhs, e.rhs
    forms = [F]
    try:
        with limit(8):
            for g in (sp.simplify, sp.factor, sp.expand, lambda q: sp.logcombine(q, force=True), sp.powsimp):
                try:
                    forms.append(g(F))
                except Exception:
                    pass
            if R.free_symbols and all(str(c).startswith('C') for c in R.free_symbols):
                for q in list(forms):                     # ln Q = C is Q = C, and Q^r = C is Q = C: still an arbitrary constant
                    q = sp.logcombine(q, force=True)
                    if isinstance(q, sp.log):
                        q = q.args[0]
                        forms += [q, sp.simplify(q)]
                    if q.is_Pow and q.exp.is_Rational and q.exp not in (0, 1):
                        forms.append(q.base)
                    qs = [z.exp.q for z in q.atoms(sp.Pow) if z.exp.is_Rational and z.exp.q > 1]
                    if qs:                                # Q^(3/2) (...)^(1/2) = C: raised to the power 2, no roots are left
                        forms.append(sp.factor(sp.simplify(sp.powsimp(sp.expand_power_base(q ** sp.ilcm(*qs, 1), force=True), force=True))))
                for q in list(forms):
                    c, rest = q.as_coeff_Mul()
                    if c not in (0, 1) and c.is_number:
                        forms.append(rest)
    except (TimeUp, Exception):
        pass
    best = ans
    for q in sorted({q for q in forms if q.free_symbols}, key=lambda q: (sp.count_ops(q), len(str(q)))):
        if q == F:
            break
        try:
            w = Answer(sp.Eq(q, R), ans.engine, ans.conditions, ans.entry, ans.steps)
            if checker.check(w).level == 'yes':
                return w
        except Exception:
            continue
    return best


def own_side(ans, checker):
    if checker.p.type == 'ode':
        from .odemore import one_log, real_form
        try:
            with limit(5):
                w = real_form(checker.p.data, ans.value)
                if w is None and isinstance(ans.value, sp.Expr) and any(one_log(q) != q for q in ans.value.atoms(sp.log)):
                    w = ans.value.replace(lambda q: isinstance(q, sp.log), one_log)
            if w is not None and checker.check(Answer(w, ans.engine, ans.conditions)).level == 'yes':
                return Answer(w, ans.engine, ans.conditions, ans.entry, ans.steps)
        except (TimeUp, Exception):
            pass
    return ans


def tidier(ans, checker):
    """The simplest form that still passes the numerical check, then written as in a textbook (gr/polish.py)."""
    from .polish import polish
    if checker.p.type == 'ode' and not checker.p.data['ics']:
        from .odemore import any_sign
        try:
            w = any_sign(ans.value)
            if w is not None and checker.check(Answer(w, ans.engine, ans.conditions)).level == 'yes':
                return Answer(w, ans.engine, ans.conditions, ans.entry, ans.steps)
        except Exception:
            pass
    a = shorten(ans, checker)
    try:
        B = list(a.value.args) if isinstance(a.value, sp.FiniteSet) else [a.value]
        with limit(9):
            forms = [polish(b, checker.p, a.conditions) for b in B]
            if len(B) > 1:                              # every branch, or none
                forms = [[sp.FiniteSet(*[f[0] if f else b for f, b in zip(forms, B)])]] if any(forms) else [[]]
            for r in forms[0]:
                if checker.check(Answer(r, a.engine, a.conditions)).level == 'yes':
                    return Answer(r, a.engine, a.conditions, a.entry, a.steps)
    except TimeUp:
        pass
    except Exception:
        pass
    return a


def shorten(ans, checker):
    if isinstance(ans.value, sp.FiniteSet):         # several branches: each on its own
        try:
            with limit(6):
                r = sp.FiniteSet(*[min((b, sp.simplify(b)), key=weight) for b in ans.value.args])
                if r != ans.value and checker.check(Answer(r, ans.engine, ans.conditions)).level == 'yes':
                    return Answer(r, ans.engine, ans.conditions, ans.entry, ans.steps)
        except (TimeUp, Exception):
            pass
        return ans
    best = [ans.value]
    try:
        with limit(9):
            for r in plainer(ans.value):
                best.append(r)
    except TimeUp:
        pass
    keep = not uncancelled(ans.value)
    for r in sorted(dict.fromkeys(best), key=weight):
        if r == ans.value:
            return ans
        if keep and uncancelled(r):                 # never undo a cancelled common factor
            continue
        try:
            with limit(6):
                if checker.check(Answer(r, ans.engine, ans.conditions)).level == 'yes':
                    return Answer(r, ans.engine, ans.conditions, ans.entry, ans.steps)
        except TimeUp:
            continue
    return ans


def number(y):
    if y is None:
        return ''
    if isinstance(y, (list, tuple)):
        return ', '.join(number(z) for z in y[:4]) + (', …' if len(y) > 4 else '')
    y = mp.mpmathify(y)
    if isinstance(y, mp.mpc):
        if abs(y.imag) < 1e-12 * abs(y):
            y = y.real
        else:
            return '%s %s %s i' % (mp.nstr(y.real, 10), '+' if y.imag > 0 else '-', mp.nstr(abs(y.imag), 10))
    return mp.nstr(y, 12)


def sample(v):
    return ', '.join('%s = %s' % (sp.latex(k), sp.latex(z).replace('frac', 'tfrac')) for k, z in sorted(v.items(), key=lambda q: str(q[0])))


def problem(p):
    """What the reader understood."""
    return dict(read=p.latex(), given=[sp.latex(c, **TEX) for c in p.conditions], assumed=[sp.latex(c, **TEX) for c in p.assumed], fixed=[sp.latex(c, **TEX) for c in p.fixed],
                whole=[sp.latex(s) for s in p.letters if s.is_integer])


def told(steps, several):
    """Steps in plain words, and the letters chosen for a single entry."""
    out, letters = [], ''
    for s in steps:
        if not s:                               # carries a route for the worked steps, and no words
            continue
        m = re.fullmatch(r'substitute \$(\S+) (?:=|\\to) (.+)\$', s)
        if m:
            s = 'replace $%s$ by $%s$' % (m[1], m[2])
        elif s.startswith('take $') and s.endswith('$'):
            L = ', '.join(q for q in s[6:-1].split(', ') if len(q.split(' = ')) != 2 or q.split(' = ')[0] != q.split(' = ')[1])
            if not several:
                letters = L
                continue
            if not L:
                continue
            s = 'in the entry, take $%s$' % L
        out.append(s)
    return out, letters


def implied(c, p):
    """Does the condition hold at every one of many values allowed by the problem's own conditions?"""
    import random
    from .numeric import cond
    from .sample import values
    if p.type in ('indefinite', 'ode', 'odes') and c.free_symbols - set(p.letters):
        return False                            # a limit on x, or on a constant, is part of the answer
    try:
        test = cond(c)
        rng = random.Random(5)
        for _ in range(60):
            v = values(sorted(c.free_symbols, key=str), p.conditions + p.assumed, rng, whole={s for s in p.letters if s.is_integer})
            if v is None or not test({k: mp.mpf(int(z.p)) / int(z.q) for k, z in v.items()}):
                return False
        return True
    except Exception:
        return False


def code(v):
    """The answer as SymPy and as Maxima input, for the copy buttons; a key is left out when that system has no name for it."""
    out = {}
    try:
        e = to_sympy(v) if isinstance(v, sp.Basic) else v
    except Exception:
        return out
    ours = tuple(c for c in (getattr(F, n, None) for n in F.MP) if isinstance(c, type) and issubclass(c, sp.Function))
    if not isinstance(e, sp.Basic) or ours and e.atoms(*ours) or e.has(sp.Dummy):
        return out
    syms = sorted(e.free_symbols, key=str)
    names = [str(z) for z in syms]
    if all(n.isidentifier() for n in names):
        head = 'from sympy import *\n' + ("%s = symbols('%s')\n" % (', '.join(names), ' '.join(names)) if names else '')
        out['sympy'] = head + 'answer = ' + sp.sstr(e)
    from . import maxima
    named = {z: str(z) for z in syms}

    def w(t):
        """SymPy's own text, which Maxima reads once names differ; maxima.write is the test that every name exists."""
        t = sp.sympify(t).replace(lambda h: isinstance(h, sp.harmonic) and len(h.args) == 1, lambda h: sp.digamma(h.args[0] + 1) + sp.EulerGamma)
        maxima.write(t, named)
        text = sp.sstr(t)
        for n, m in sorted(maxima.OUT.items(), key=lambda q: -len(q[0])):
            if n != m:
                text = re.sub(r'\b%s\(' % n, m + '(', text)
        for n, m in (('pi', '%pi'), ('E', '%e'), ('I', '%i'), ('oo', 'inf'), ('EulerGamma', '%gamma')):
            text = re.sub(r'(?<![\w%%])%s(?![\w(])' % n, m, text)
        return text
    try:
        if isinstance(e, sp.MatrixBase):
            body = 'matrix(%s)' % ', '.join('[%s]' % ', '.join(w(t) for t in e.row(i)) for i in range(e.rows))
        elif isinstance(e, sp.FiniteSet) or isinstance(e, sp.Tuple) and all(isinstance(t, sp.Expr) for t in e.args):
            body = '[%s]' % ', '.join(w(t) for t in e.args)
        elif isinstance(e, (sp.Tuple, tuple)):
            raise maxima.NoAnswer('a list of results')
        else:
            body = w(e)
        out['maxima'] = 'answer: %s;' % body
    except Exception:
        pass
    return out


def result(p, r):
    """Everything the page shows about a finished problem."""
    out = dict(problem(p), kind=p.type, seconds=round(r['seconds'], 1), tried=r['tried'])
    if p.type in ('transform', 'ilaplace'):
        from .kernels import NAMES as KINDS
        from .types.transform import DEFINITION
        k = p.data.get('kind', 'ilaplace')
        out.update(transform=KINDS[k], definition=DEFINITION[k])
    a, v = r['answer'], r['verdict']
    from .types.everyday import TASKS, describe
    if p.type in TASKS:
        out.update(describe(p, a, v))
    elif p.type in ('ode', 'odes', 'matrix', 'inequality', 'multiple', 'region', 'vector', 'extrema', 'converges', 'fourierseries', 'powerseries', 'approx', 'series2', 'fouriervalue', 'diffs', 'domains', 'monotone'):
        import importlib
        out.update(importlib.import_module('.types.' + p.type, __package__).describe(p, a, v))
    if v and v.level in ('yes', 'twice', 'partial'):
        known = set(p.conditions + p.assumed)
        cs = []
        for c in a.conditions:
            try:
                c = sp.simplify(c)
            except Exception:
                pass
            if c not in (sp.true, sp.false) and c not in known and sp.latex(c, **TEX) not in cs and not implied(c, p):
                cs.append(sp.latex(c, **TEX))
        entries = [e for e in a.entry.split(', ') if e]
        fixes = [s for s in a.steps if s in MENDED or s.startswith(('Only real solutions', 'Only the solutions between', 'Only the solutions with', 'Left out, because', 'No formula was found for the decimal'))]        # done to the answer, so told after where it came from
        steps, letters = told([s for s in a.steps if s not in fixes], len(entries) > 1)
        shown = a.value.xreplace({q: sp.Float(q, 15) for q in a.value.atoms(sp.Float)}) if p.type == 'solve' else a.value
        out.update(state='solved', answer=sp.latex(shown, **TEX), plain=str(shown), level=v.level, second=v.second,
                   engine=NAMES[a.engine], entries=entries, steps=steps, after=fixes, letters=letters, conditions=cs,
                   samples=[dict(at=sample(s), integral=number(y), answer=number(z)) for s, y, z in v.samples])
        if not entries:                         # the cited form, when another one is shown because it holds more widely
            for b, _ in r.get('good', []):
                if b.entry and limited(b, p):
                    out['also'] = dict(entry=b.entry.split(', ')[0], conditions=[sp.latex(sp.simplify(c), **TEX) for c in b.conditions if p.data['x'] in c.free_symbols])
                    break
        try:
            from .scope import outside, special
            with limit(6):
                S = special(p.data.get('inner', p), a)
                cs += [s['need'] for s in S if s['need'] not in cs]
                out['cases'] = [dict(when=s['when'], text=s['text']) for s in S + outside(p.data.get('inner', p), a) if s['text']]
        except (TimeUp, Exception):
            pass
        if v.note and 'note' not in out:
            out['note'] = v.note
        from .worked import MISSING, worked
        out['worked'] = worked(p, a)
        if MISSING:
            out['missing'] = dict(MISSING)          # why there are no steps: the tests print it
        out['code'] = code(a.value)
        if p.type == 'value':
            out.update(value_line(p, a, out))
        if 'text' in out:                           # a set is written as an inequality again
            out.update(plain=out.pop('text'), answer=out.pop('tex'))
        if p.type in ('ode', 'odes') and out['worked']:
            out.update(steps_checked(p, out))
        elif out['worked']:
            out.update(steps_tested(p, out))
        from .types.plot import attach
        try:
            with limit(12):
                pic = attach(p, a)
        except TimeUp:
            pic = None
        if pic:
            out['plot'] = pic
        if p.type in ('solve', 'ode', 'odes'):
            out['samples'] = [dict(at=sample(s), integral=number(z)) for s, y, z in v.samples]
        elif p.type in ('matrix', 'extrema') or p.type == 'vector' and 'inner' not in p.data:
            out['samples'] = [dict(at=sample(s), integral='passed') for s, y, z in v.samples] if p.letters else []
    else:
        out.update(state='diverges' if r['diverges'] else 'number' if r['numbers'] and p.type != 'indefinite' else 'none', reason=(r['trouble'] or [''])[-1],
                   samples=[dict(at=sample(s), integral=number(y)) for s, y in r['numbers']])
        if p.type == 'region' and r['numbers'] and r['checker'].none and not r['checker'].empty:
            from .types.region import SOME
            out['note'] = SOME
        if p.type == 'inequality':
            from .inequality import why
            out['reason'] = out['reason'] or why(p)
        if p.type == 'converges':
            out['reason'] = 'none of the tests that the solver knows settles it'
        if p.type in ('ode', 'odes'):
            from . import numsolve
            try:
                got = numsolve.solve(p)
                out.update(state='numeric', plot=got['plot'], words=got['words'])
                return out                          # an answer that failed the check is of no use beside the numbers
            except numsolve.Cannot as e:
                out['reason'] = out['reason'] or str(e)
            except Exception:
                pass
        if a is not None and not r['diverges'] and not a.value.has(sp.oo, sp.nan, sp.zoo):
            out.update(unchecked=sp.latex(a.value, **TEX), engine=NAMES[a.engine], entries=[e for e in a.entry.split(', ') if e], why=v.reason)
    return out


def value_line(p, a, out):
    """cos(pi) + sin(pi/2) = 0, and with 20 digits (or as many as asked) where the value is not a fraction: sin(1) ≈ 0.84147…;
    with letters given values: x^2 + 1 = 3^2 + 1 = 10 for x = 3."""
    from .types.value import number
    d = p.data
    n = d.get('digits', 20)
    try:
        with limit(10):
            y = number(d['typed'], n + 10)
    except Exception:
        return {}
    dec = number_text(y, n)
    read, ans = out.get('read', ''), out.get('answer', '')
    line = read if ans == read else read + ' = ' + ans
    re_, im_ = a.value.as_real_imag()
    if dec and not (re_.is_Rational and im_.is_Rational):    # 120, 2i: nothing to add
        line += ' \\approx ' + dec
    if d.get('letters') is not None:
        if '\\frac{1}{\\frac' in read:                      # sin(1/2) 1/(1/2): the values put in, but clumsily; leave that step out
            line = line[len(read) + 3:] if line.startswith(read + ' = ') else line[len(read):].lstrip()
        line = sp.latex(d['letters'], order='none', ln_notation=True) + ' = ' + line + '\\quad\\text{for } ' + ',\\ '.join(
            '%s = %s' % (sp.latex(k), sp.latex(v)) for k, v in d['given'])
    return dict(statement=line) if line != read + ' = ' + ans else {}


def number_text(y, digits):
    with mp.workdps(digits + 15):                       # abs() and re() round to the working precision
        return _number_text(mp.mpmathify(y), digits)


def _number_text(y, digits):
    if isinstance(y, mp.mpc) and abs(y.imag) > mp.mpf(10)**-25 * abs(y):
        if abs(y.real) <= mp.mpf(10)**-25 * abs(y):
            return '%s\\,i' % mp.nstr(y.imag, digits)
        return '%s %s %s\\,i' % (mp.nstr(y.real, digits), '+' if y.imag > 0 else '-', mp.nstr(abs(y.imag), digits))
    y = mp.re(y)
    t = mp.nstr(y, digits)
    if 'e' in t:
        m, x = t.split('e')
        return '%s \\times 10^{%d}' % (m, int(x))
    return t


def steps_tested(p, out):
    """Each statement of the steps that can be read back tested by putting numbers in (gr/stepgeneral.py). Steps with a statement
    that fails are not shown. Statements that only name a value (u = kx) are not counted."""
    from .stepgeneral import check
    try:
        with limit(10):
            R = check(p, out['worked'], out.get('answer'))
    except (TimeUp, Exception):
        return {}
    V = [v for v, _, why in R if not (v == 'unread' and ('names a value' in why or 'not an equation' in why))]
    if 'wrong' in V:
        return dict(worked=[], withheld='The worked steps failed their own check and are not shown.')
    return dict(checked=[V.count('right'), len(V)]) if V.count('right') else {}


def steps_checked(p, out):
    """Each statement of the steps tested (gr/stepcheck.py). Steps with a statement that fails are not shown: no steps are better than wrong ones."""
    from .stepcheck import check
    try:
        with limit(4):
            V = [v for v, _, _ in check(p, out)]
    except (TimeUp, Exception):
        return {}
    if 'wrong' in V:
        return dict(worked=[], withheld='The worked steps failed their own check and are not shown.')
    return dict(checked=[V.count('right'), len(V)])
