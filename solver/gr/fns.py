"""Every function the solver knows: how it is named in SymPy and how it is calculated.

Functions SymPy lacks (or defines differently) are declared here as plain SymPy
functions with a numerical rule, so they can be matched, printed and checked like any other.
"""
import mpmath as mp
import sympy as sp

MP = {}      # function name -> mpmath rule
TEX = {}     # function name -> LaTeX maker, given the already printed arguments


def _declare(name, nargs, rule, tex):
    cls = type(name, (sp.Function,), {'nargs': nargs, '_latex': lambda self, p, exp=None: (
        tex(*[p._print(a) for a in self.args]) if exp is None
        else r'\left(%s\right)^{%s}' % (tex(*[p._print(a) for a in self.args]), exp))})
    MP[name] = rule
    TEX[name] = tex
    return cls


def _real(z):
    z = mp.mpmathify(z)
    return z.real if isinstance(z, mp.mpc) and z.imag == 0 else z


def _legendre(which):
    def rule(nu, mu, z):
        z = _real(z)
        cut = not isinstance(z, mp.mpc) and -1 < z < 1
        return which(nu, mu, z, type=2 if cut else 3)
    return rule


def _struve_l(nu, z):
    return mp.struvel(nu, z)


def _anger(nu, z):
    return mp.angerj(nu, z)


def _lommel_s(mu, nu, z):
    return z**(mu + 1) / ((mu - nu + 1) * (mu + nu + 1)) * mp.hyp1f2(
        1, (mu - nu + 3) / 2, (mu + nu + 3) / 2, -z * z / 4)


def _lommel_S(mu, nu, z):
    return mp.lommels2(mu, nu, z)


def _lobachevsky(x):
    """L(x) = -integral of ln cos t from 0 to x."""
    return x * mp.ln2 - mp.clsin(2, mp.pi - 2 * x) / 2 if abs(x) <= mp.pi / 2 else mp.nan


def _bessel_aux(x):
    """beta(x) = [psi((x+1)/2) - psi(x/2)]/2."""
    return (mp.psi(0, (x + 1) / 2) - mp.psi(0, x / 2)) / 2


_r2pi = lambda: mp.sqrt(2 / mp.pi)
t2 = lambda f: lambda a, b: r'%s_{%s}\left(%s\right)' % (f, a, b)
t3 = lambda f: lambda a, b, c: r'%s_{%s}^{%s}\left(%s\right)' % (f, a, b, c)

Hyp21 = _declare('Hyp21', 4, mp.hyp2f1, lambda a, b, c, z: r'{}_2F_1\left(%s,%s;%s;%s\right)' % (a, b, c, z))
Hyp11 = _declare('Hyp11', 3, mp.hyp1f1, lambda a, c, z: r'{}_1F_1\left(%s;%s;%s\right)' % (a, c, z))
HypU = _declare('HypU', 3, mp.hyperu, lambda a, c, z: r'\Psi\left(%s,%s;%s\right)' % (a, c, z))
ParD = _declare('ParD', 2, mp.pcfd, t2('D'))
WhitM = _declare('WhitM', 3, mp.whitm, lambda k, m, z: r'M_{%s,%s}\left(%s\right)' % (k, m, z))
WhitW = _declare('WhitW', 3, mp.whitw, lambda k, m, z: r'W_{%s,%s}\left(%s\right)' % (k, m, z))
StruveH = _declare('StruveH', 2, mp.struveh, t2(r'\mathbf{H}'))
StruveL = _declare('StruveL', 2, _struve_l, t2(r'\mathbf{L}'))
AngerJ = _declare('AngerJ', 2, _anger, t2(r'\mathbf{J}'))
WeberE = _declare('WeberE', 2, mp.webere, t2(r'\mathbf{E}'))
LommelS1 = _declare('LommelS1', 3, _lommel_s, lambda m, n, z: r's_{%s,%s}\left(%s\right)' % (m, n, z))
LommelS2 = _declare('LommelS2', 3, _lommel_S, lambda m, n, z: r'S_{%s,%s}\left(%s\right)' % (m, n, z))
LegP = _declare('LegP', 3, _legendre(mp.legenp), t3('P'))
LegQ = _declare('LegQ', 3, _legendre(mp.legenq), t3('Q'))
Lague = _declare('Lague', 3, mp.laguerre, t3('L'))
Gegen = _declare('Gegen', 3, mp.gegenbauer, t3('C'))
JacP = _declare('JacP', 4, mp.jacobi, lambda n, a, b, z: r'P_{%s}^{(%s,%s)}\left(%s\right)' % (n, a, b, z))
FresS = _declare('FresS', 1, lambda x: mp.fresnels(x * _r2pi()), lambda x: r'S\left(%s\right)' % x)
FresC = _declare('FresC', 1, lambda x: mp.fresnelc(x * _r2pi()), lambda x: r'C\left(%s\right)' % x)
EllPi = _declare('EllPi', 3, lambda phi, n, k: mp.ellippi(n, phi, k * k),
                 lambda p, n, k: r'\Pi\left(%s,%s,%s\right)' % (p, n, k))
Lobach = _declare('Lobach', 1, _lobachevsky, lambda x: r'L\left(%s\right)' % x)
BetaF = _declare('BetaF', 1, _bessel_aux, lambda x: r'\beta\left(%s\right)' % x)
BetaInc = _declare('BetaInc', 3, lambda x, p, q: mp.betainc(p, q, 0, x),
                   lambda x, p, q: r'\mathrm{B}_{%s}\left(%s,%s\right)' % (x, p, q))
Euler = _declare('Euler', 1, lambda n: mp.mpf(mp.eulernum(int(n))), lambda n: r'E_{%s}' % n)
BernP = _declare('BernP', 2, lambda n, x: mp.bernpoly(int(n), x), lambda n, x: r'B_{%s}\left(%s\right)' % (n, x))
EulerP = _declare('EulerP', 2, lambda n, x: mp.eulerpoly(int(n), x), lambda n, x: r'E_{%s}\left(%s\right)' % (n, x))
Bern = _declare('Bern', 1, lambda n: mp.bernoulli(int(n)), lambda n: r'B_{%s}' % n)
KelvBer = _declare('KelvBer', 2, mp.ber, t2(r'\operatorname{ber}'))
KelvBei = _declare('KelvBei', 2, mp.bei, t2(r'\operatorname{bei}'))
KelvKer = _declare('KelvKer', 2, mp.ker, t2(r'\operatorname{ker}'))
KelvKei = _declare('KelvKei', 2, mp.kei, t2(r'\operatorname{kei}'))
DoubleFact = _declare('DoubleFact', 1, mp.fac2, lambda n: r'\left(%s\right)!!' % n)
PFQ = None


def _pfq(*a):
    p, q = int(a[0]), int(a[1])
    return mp.hyper(list(a[2:2 + p]), list(a[2 + p:2 + p + q]), a[-1])


class HypPFQ(sp.Function):
    """General pFq; first two arguments are p and q."""
    def _latex(self, p, exp=None):
        n, m = int(self.args[0]), int(self.args[1])
        A = [p._print(a) for a in self.args[2:]]
        s = r'{}_{%d}F_{%d}\left(%s;%s;%s\right)' % (n, m, ','.join(A[:n]), ','.join(A[n:n + m]), A[-1])
        return s if exp is None else r'\left(%s\right)^{%s}' % (s, exp)


MP['HypPFQ'] = _pfq


def _harmonic_tex(e, printer, exp=None):
    s = 'H_{%s}' % printer._print(e.args[0])
    if len(e.args) > 1:
        s += '^{(%s)}' % printer._print(e.args[1])
        return s if exp is None else r'\left(%s\right)^{%s}' % (s, exp)
    return s if exp is None else '%s^{%s}' % (s, exp)


sp.harmonic._latex = _harmonic_tex                           # H_k; SymPy writes harmonic(k)

# SymPy's own functions, by class name.
MP.update({
    'exp': mp.exp, 'log': mp.log, 'sin': mp.sin, 'cos': mp.cos, 'tan': mp.tan, 'cot': mp.cot, 'sec': mp.sec,
    'csc': mp.csc, 'sinh': mp.sinh, 'cosh': mp.cosh, 'tanh': mp.tanh, 'coth': mp.coth, 'sech': mp.sech,
    'csch': mp.csch, 'asin': mp.asin, 'acos': mp.acos, 'atan': mp.atan, 'acot': mp.acot, 'asinh': mp.asinh,
    'acosh': mp.acosh, 'atanh': mp.atanh, 'acoth': mp.acoth, 'asec': mp.asec, 'acsc': mp.acsc,
    'atan2': mp.atan2, 'Abs': abs, 'sign': mp.sign, 're': mp.re, 'im': mp.im, 'arg': mp.arg,
    'conjugate': mp.conj, 'floor': mp.floor, 'ceiling': mp.ceil, 'gamma': mp.gamma, 'loggamma': mp.loggamma,
    'factorial': mp.factorial, 'factorial2': mp.fac2, 'binomial': mp.binomial, 'beta': mp.beta,
    'RisingFactorial': mp.rf, 'FallingFactorial': mp.ff,
    'polygamma': lambda n, z: mp.psi(int(n), z) if n == int(n) else mp.nan, 'digamma': mp.digamma,
    'uppergamma': lambda a, z: mp.gammainc(a, z), 'lowergamma': lambda a, z: mp.gammainc(a, 0, z),
    'erf': mp.erf, 'erfc': mp.erfc, 'erfi': mp.erfi, 'Ei': mp.ei, 'li': mp.li, 'Si': mp.si, 'Ci': mp.ci,
    'Shi': mp.shi, 'Chi': mp.chi, 'expint': mp.expint, 'fresnels': mp.fresnels, 'fresnelc': mp.fresnelc,
    'zeta': mp.zeta, 'dirichlet_eta': mp.altzeta, 'polylog': mp.polylog, 'lerchphi': mp.lerchphi,
    'besselj': mp.besselj, 'bessely': mp.bessely, 'besseli': mp.besseli, 'besselk': mp.besselk,
    'hankel1': mp.hankel1, 'hankel2': mp.hankel2, 'airyai': mp.airyai, 'airybi': mp.airybi,
    'legendre': mp.legendre, 'hermite': mp.hermite, 'chebyshevt': mp.chebyt, 'chebyshevu': mp.chebyu,
    'elliptic_k': mp.ellipk, 'elliptic_f': mp.ellipf,
    'elliptic_e': lambda *a: mp.ellipe(*a), 'elliptic_pi': lambda *a: mp.ellippi(*a),
    'LambertW': lambda z, k=0: mp.lambertw(z, int(k)), 'Min': min, 'Max': max, 'Heaviside': lambda x, h=.5: (
        mp.mpf(1) if x > 0 else mp.mpf(0) if x < 0 else mp.mpf(.5)),
    'meijerg': None, 'hyper': None, 'bernoulli': lambda n, *a: mp.bernoulli(int(n)), 'harmonic': lambda n, *a: (
        mp.digamma(n + 1) + mp.euler if not a or a[0] == 1 else mp.zeta(a[0]) - mp.zeta(a[0], n + 1)), 'euler': lambda n: mp.mpf(mp.eulernum(int(n))),
    'sqrt': mp.sqrt,
})


def to_sympy(e):
    """Rewrite our own functions as SymPy's where an exact counterpart exists (for the SymPy engine)."""
    s = sp.sqrt(2 / sp.pi)
    rules = {
        Hyp21: lambda a, b, c, z: sp.hyper([a, b], [c], z), Hyp11: lambda a, c, z: sp.hyper([a], [c], z),
        FresS: lambda x: sp.fresnels(x * s), FresC: lambda x: sp.fresnelc(x * s),
        LegP: lambda n, m, z: sp.legendre(n, z) if m == 0 else sp.assoc_legendre(n, m, z),
        Lague: lambda n, a, z: sp.assoc_laguerre(n, a, z), Gegen: lambda n, a, z: sp.gegenbauer(n, a, z),
        JacP: lambda n, a, b, z: sp.jacobi(n, a, b, z), EllPi: lambda p, n, k: sp.elliptic_pi(n, p, k**2),
        DoubleFact: lambda n: sp.factorial2(n), Bern: lambda n: sp.bernoulli(n), Euler: lambda n: sp.euler(n),
        StruveH: lambda n, z: z**(n + 1) / (2**n * sp.sqrt(sp.pi) * sp.gamma(n + sp.Rational(3, 2))) * sp.hyper(
            [1], [sp.Rational(3, 2), n + sp.Rational(3, 2)], -z**2 / 4),
        BetaF: lambda x: (sp.digamma((x + 1) / 2) - sp.digamma(x / 2)) / 2,
    }
    for c, f in rules.items():
        if e.has(c):
            e = e.replace(c, f)
    return e


# Arb (python-flint) calculates these far faster than mpmath, with a guaranteed bound on the error of each value.
import flint  # noqa: E402


def _to_arb(z):
    z = mp.mpmathify(z)
    if isinstance(z, mp.mpc):
        return flint.acb(_to_arb(z.real), _to_arb(z.imag)) if z.imag else flint.acb(_to_arb(z.real))
    s, m, e, _ = z._mpf_
    if not m:
        if not mp.isfinite(z):
            raise ValueError('infinite argument')
        return flint.arb(0)
    return flint.arb((-int(m) if s else int(m), int(e)))


def _from_arb(r):
    if isinstance(r, flint.acb):
        x, y = _from_arb(r.real), _from_arb(r.imag)
        return mp.mpc(x, y) if y else x
    m, e = r.mid().man_exp()
    return mp.ldexp(mp.mpf(int(m)), int(e))


def _quick(name, rule):
    slow = MP[name]

    def f(*a):
        if not all(mp.isfinite(z) for z in a):
            return slow(*a)
        P = mp.mp.prec
        for extra in (20, 120, 500):
            old, flint.ctx.prec = flint.ctx.prec, P + extra
            try:
                r = rule(*[flint.acb(_to_arb(z)) for z in a])
                if r.is_finite() and (r.rel_accuracy_bits() >= P - 4 or r.contains(0) and extra == 500):
                    break
            except (ValueError, TypeError, ZeroDivisionError, OverflowError):
                r = None
            finally:
                flint.ctx.prec = old
        else:
            return slow(*a)
        if r is None:
            return slow(*a)
        y = _from_arb(r)
        if isinstance(y, mp.mpc) and r.imag.contains(0):
            y = y.real
        return +y
    MP[name] = f


_quick('besselj', lambda n, z: z.bessel_j(n))
_quick('bessely', lambda n, z: z.bessel_y(n))
_quick('besseli', lambda n, z: z.bessel_i(n))
_quick('besselk', lambda n, z: z.bessel_k(n))
_quick('gamma', lambda z: z.gamma())
_quick('Hyp21', lambda a, b, c, z: z.hypgeom_2f1(a, b, c))
_quick('Hyp11', lambda a, b, z: z.hypgeom_1f1(a, b))
_quick('HypU', lambda a, b, z: z.hypgeom_u(a, b))
_quick('uppergamma', lambda a, z: z.gamma_upper(a))
_quick('lowergamma', lambda a, z: z.gamma_lower(a))
_quick('erf', lambda z: z.erf())
_quick('erfc', lambda z: z.erfc())
_quick('digamma', lambda z: z.digamma())
MP['WhitW'] = lambda k, m, z: mp.exp(-z / 2) * z**(m + .5) * MP['HypU'](m - k + .5, 1 + 2 * m, z)
MP['WhitM'] = lambda k, m, z: mp.exp(-z / 2) * z**(m + .5) * MP['Hyp11'](m - k + .5, 1 + 2 * m, z)
MP['StruveH'] = lambda n, z: (z / 2)**(n + 1) * mp.hyp1f2(1, 1.5, n + 1.5, -z * z / 4) / (
    mp.gamma(1.5) * mp.gamma(n + 1.5)) if abs(z) < 12 else mp.struveh(n, z)
