"""Answers written as in a textbook, and steps for the standard problems that once had none."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sympy as sp
from gr.polish import polish
from gr.present import tidy
from gr.problem import Answer
from gr.reader import read
from gr.solve import TYPES
from gr.worked import worked


def checker_for(p):
    c = TYPES[p.type].checker(p)
    if hasattr(c, 'prepare'):
        c.prepare()
    return c


# problem, an answer as an engine gives it, the form shown (functions that must be gone, or the exact form)
FORMS = [
    ('int(1/(x^2-5*x+6), x)', 'log(x-3)-log(x-2)', 'log(Abs(x-3))-log(Abs(x-2))'),
    ('int(sec(x)^3, x)', '-log(sin(x)-1)/4+log(sin(x)+1)/4-sin(x)/(2*sin(x)**2-2)', 'log(Abs(sec(x)+tan(x)))/2+sec(x)*tan(x)/2'),
    ('int(1/(sin(x)*cos(x)), x)', '-log(sin(x)**2-1)/2+log(sin(x))', 'log(Abs(sin(x)))-log(Abs(cos(x)))'),
    ('int(1/(a+b*cos(x))^2, x, 0, pi) for a>b, b>0', 'pi*a*sqrt(a**2-b**2)*(a**4-2*a**2*b**2+b**4)/(a**8-4*a**6*b**2+6*a**4*b**4-4*a**2*b**6+b**8)', 'pi*a/(a**2-b**2)**Rational(3,2)'),
    ("dsolve(y'' + 2*b*y' + w^2*y = 0, y(x)) for w>b", 'C1*exp(-x*(b-sqrt(b**2-w**2)))+C2*exp(-x*(b+sqrt(b**2-w**2)))', '(C1*cos(x*sqrt(w**2-b**2))+C2*sin(x*sqrt(w**2-b**2)))*exp(-b*x)'),
    ('sum(x^(3*k)/(3*k)!, k, 0, oo)', 'hyper((),(Rational(1,3),Rational(2,3)),x**3/27)', 'exp(x)/3+2*exp(-x/2)*cos(sqrt(3)*x/2)/3'),
    ('sum(sin(k*x)/k, k, 1, oo) for 0<x<2*pi', '(-x-atan2(-sin(x),1-cos(x))+atan2(sin(x),cos(x)-1)+2*pi*floor((x+pi)/(2*pi)))/2', 'pi/2-x/2'),
    ('int((exp(-a*x)-exp(-b*x))^2/x^2, x, 0, oo)', 'log((2*a/(a+b))**(2*a)*(2*b/(a+b))**(2*b))', '2*a*log(2*a/(a+b))+2*b*log(2*b/(a+b))'),
    ('fourier(exp(-x^2)*cos(x), x, k)', 'sqrt(2)*(exp(k)+1)*exp(-k**2/4-k/2-Rational(1,4))/4', 'sqrt(2)*exp(-k**2/4-Rational(1,4))*cosh(k/2)/2'),
]

STEPS = [
    ('int(csc(x)^3, x)', 'log(1-cos(x))/4-log(cos(x)+1)/4-cos(x)/(2*sin(x)**2)', 'reduction formula'),
    ('int(csc(x)^5, x)', '3*log(tan(x/2))/8-cos(x)/(4*sin(x)**4)-3*cos(x)/(8*sin(x)**2)', 'reduction formula'),
    ('int(1/(x^4+4), x)', '(-log(x**2-2*x+2)+log(x**2+2*x+2)+2*atan(x-1)+2*atan(x+1))/16', 'denominator factors'),
    ('int(sqrt((1-x)/(1+x)), x)', 'sqrt(1-x**2)+asin(x)', 'multiply top and bottom'),
    ('int(1/(sin(x)^2+2*cos(x)^2), x)', 'sqrt(2)*atan(tan(x)/sqrt(2))/2', r'\tan x'),
    ('int(1/(4+2*sin(3*x)+cos(3*x)), x)', '2*sqrt(11)*atan(sqrt(11)*(3*tan(3*x/2)+2)/11)/33', 'u = 3 x'),
    ('int(ln(sin(x)), x, 0, pi/2)', '-pi*log(2)/2', 'Add the two'),
    ('int(1/(a^2*cos(x)^2+b^2*sin(x)^2), x, 0, pi/2)', 'pi/(2*a*b)', r'\tan x'),
    ('int(x^2*exp(-a*x^2)*cos(b*x), x, 0, oo)', 'sqrt(pi)*(2*a-b**2)*exp(-b**2/(4*a))/(8*a**Rational(5,2))', 'with respect to'),
    ('sum(1/(k^2+k), k, 1, n)', 'n/(n+1)', 'telescopes'),
    ('int(ln(4+x^2)/(1+x^2), x, 0, oo)', 'pi*log(3)', 'parameter'),
    ('int((exp(-a*x)-exp(-b*x))^2/x^2, x, 0, oo)', '2*a*log(2*a)+2*b*log(2*b)-2*(a+b)*log(a+b)', 'Frullani'),
    ('int((arctan(p*x)-arctan(q*x))/x, x, 0, oo) for p>0, q>0', 'pi*log(p/q)/2', 'Frullani'),
    ('int((tanh(3*x)-tanh(x))/x, x, 0, oo)', 'log(3)', 'Frullani'),
    ('int(ln(1+x)/(1+x^2), x, 0, 1)', 'pi*log(2)/8', 'tan t'),
    ('int(x^2/sinh(x)^2, x, 0, oo)', 'pi**2/6', 'sinh^2'),
    ('int(cos(a*x)/cosh(x), x, -oo, oo)', 'pi/cosh(pi*a/2)', 'partial fractions'),
    ('fourier(1/cosh(x), x, k)', 'sqrt(2)*sqrt(pi)/(2*cosh(pi*k/2))', 'partial fractions'),
    ('sum((-1)^(k+1)/k^s, k, 1, oo) for s>0', '(1-2**(1-s))*zeta(s)', r'\eta'),
    ('int(x^(a-1)/(1+x^b), x, 0, oo) for b>a', 'pi/(b*sin(pi*a/b))', 'reflection'),
    ('int(x*exp(-a*x)*sin(b*x), x, 0, oo)', '2*a*b/(a**2+b**2)**2', 'imaginary part'),
    ('sum((-1)^k/(2*k+1)^5, k, 0, oo)', '5*pi**5/1536', 'secant'),
    ('sum(cos(k*x)/2^k, k, 0, oo)', '(4-2*cos(x))/(5-4*cos(x))', 'real part'),
    ('sum((-1)^(k+1)/(k*(k+1)), k, 1, oo)', '2*log(2)-1', 'logarithm series'),
    ('sum(binomial(n,k)^2, k, 0, n)', 'binomial(2*n,n)', 'Vandermonde'),
    ('sum(binomial(n,k)/(k+1), k, 0, n)', '(2**(n+1)-1)/(n+1)', 'binomial theorem'),
    ('sum(k*k!, k, 1, n)', 'factorial(n+1)-1', 'difference'),
    ('sum(1/(sqrt(k)+sqrt(k+1)), k, 1, n)', 'sqrt(n+1)-1', 'cancels'),
    ('sum((-1)^k*k^2, k, 1, n)', '(-1)**n*n*(n+1)/2', 'difference'),
    ('solve([a*x+b*y=1, b*x+a*y=1], [x, y]) for a>b', 'FiniteSet((1/(a+b),1/(a+b)))', 'Cramer'),
    ('solve([x^2+y^2=5, x*y=2], [x, y])', 'FiniteSet((1,2),(2,1),(-1,-2),(-2,-1))', 'neither'),
    ('solve([x^2-y^2=3, x^2+y^2=5], [x, y])', 'FiniteSet((2,1),(2,-1),(-2,1),(-2,-1))', 'linear in them'),
    ('solve([x+y+z=6, x*y+y*z+z*x=11, x*y*z=6], [x, y, z])', 'FiniteSet((1,2,3),(1,3,2),(2,1,3),(2,3,1),(3,1,2),(3,2,1))', 'Vieta'),
    ('solve([1/x+1/y=5/6, x+y=5], [x, y])', 'FiniteSet((2,3),(3,2))', 'must not be zero'),
    ('solve([2/x+3/y=2, 1/x-1/y=1/6], [x, y])', 'FiniteSet((2,3))', 'Turn them over'),
    ('sum(atan(1/(k^2+k+1)), k, 0, oo)', 'pi/2', 'telescopes'),
    ('solve(4^x-3*2^x+2=0, x)', 'FiniteSet(0,1)', 'positive for real'),
    ('solve(cosh(x)=2, x)', 'FiniteSet(log(2+sqrt(3)),log(2-sqrt(3)))', 'exponentials'),
    ('solve([2^x*2^y=32, x-y=1], [x, y])', 'FiniteSet((3,2))', 'logarithm to base'),
    ('sum(binomial(2*k,k)/4^k/(2*k-1), k, 1, oo)', '1', 'telescopes'),
    ('sum((-1)^k/(3*k+1), k, 0, oo)', '(3*log(2)+sqrt(3)*pi)/9', 'geometric series'),
]


def make(p, text):
    names = {s.name: s for s in p.letters}
    names.update({s.name: s for s in [p.data.get('x')] if isinstance(s, sp.Symbol)})
    names.update({s.name: s for s in [p.data.get('t')] if isinstance(s, sp.Symbol)})
    return sp.sympify(text, locals=names)


def test():
    for text, engine, shown in FORMS:
        p = read(text)
        got = tidy(Answer(make(p, engine), 'sympy'), checker_for(p)).value
        want = make(p, shown)
        assert got == want or sp.expand(got - want) == 0, (text, got, want)
        assert got.atoms(sp.Function) == want.atoms(sp.Function), (text, got)
    p = read('int(1/(3 + 2*sin(x)), x)')
    got = tidy(Answer(make(p, '2*sqrt(5)*(atan(sqrt(5)*(3*tan(x/2)+2)/5)+pi*floor((x+pi)/(2*pi)))/5'), 'sympy'), checker_for(p)).value
    assert sp.simplify(got - make(p, 'sqrt(5)*(x+2*atan(2*cos(x)/(2*sin(x)+sqrt(5)+3)))/5')) == 0, got
    # ln x stays ln x where x > 0 is known, and in a problem that contains ln x itself
    assert not any(q.has(sp.Abs) for q in polish(make(read('int(ln(x), x)'), 'x*log(x)-x'), read('int(ln(x), x)')))
    print(len(FORMS) + 1, 'answers written as in a textbook')


def test_damaged():
    """A wrong answer must not be made acceptable by changing its form."""
    n = 0
    for text, engine, _ in FORMS:
        p = read(text)
        c, e = checker_for(p), make(p, engine)
        for bad in (2 * e, e + (p.data.get('x') if p.type == 'indefinite' else 1), -e):
            if p.type == 'ode' and bad != e + 1:
                continue                                 # a multiple of a solution of y'' + ... = 0 is a solution
            for form in polish(bad, p):
                n += 1
                assert c.check(Answer(form, 'sympy')).level not in ('yes', 'twice'), (text, form)
    print(n, 'damaged answers still refused after the change of form')


def test_steps():
    def texts(ns):
        for q in ns:
            yield q['t']
            yield from texts(q['s'])
    for text, ans, words in STEPS:
        p = read(text)
        ns = worked(p, Answer(make(p, ans), 'sympy'))
        assert ns and any(words in t for t in texts(ns)), (text, ns)
        # the same problem with a wrong answer gets no steps that claim it
        v = make(p, ans)
        bad = sp.FiniteSet(*[sp.Tuple(s[0] + 1, *s[1:]) for s in v.args]) if isinstance(v, sp.FiniteSet) and isinstance(v.args[0], sp.Tuple) else sp.FiniteSet(*[s + 1 for s in v.args]) if isinstance(v, sp.FiniteSet) else 3 * v
        assert not worked(p, Answer(bad, 'sympy')), text
    p = read('int(1/(2+cos(x)), x)')                     # the tan(x/2) form jumps at pi, and the steps say so
    assert 'can jump' in worked(p, Answer(make(p, 'sqrt(3)*(x-2*atan(sin(x)/(cos(x)+sqrt(3)+2)))/3'), 'sympy'))[-1]['t']
    print(len(STEPS), 'standard problems with steps')



def test_mixed():
    """From the dev half of tests/outside-mixed.txt: Im psi(1 + i a) becomes coth, and arctan(x)/x on (0, 1) has steps."""
    import sympy as sp
    from gr.polish import digamma_imaginary
    from gr.worked_definite import log_series
    a = sp.Symbol('a', positive=True)
    e = (-sp.im(sp.polygamma(0, -sp.I * a + 1)) + sp.im(sp.polygamma(0, sp.I * a + 1))) / (2 * a)
    assert digamma_imaginary(e) == (sp.pi * a * sp.coth(sp.pi * a) - 1) / (2 * a**2), digamma_imaginary(e)
    x = sp.Symbol('x', real=True)
    steps, v = log_series(sp.atan(x) / x, x, 0, 1)
    assert v == sp.Catalan and len(steps) == 3
    from gr.reader import read
    from gr.polish import secants, expanded_exponentials
    p = read('int(sec(x)^3, x)')
    t = p.data['x']
    got = secants(-sp.log(1 - sp.sin(t)) / 4 + sp.log(sp.sin(t) + 1) / 4 + sp.sin(t) / (2 * sp.cos(t)**2), p, [])
    assert got == sp.log(sp.Abs(sp.sec(t) + sp.tan(t))) / 2 + sp.sec(t) * sp.tan(t) / 2, got
    p = read("dsolve(y'' - 3*y' + 2*y = exp(3*x), y(x), y(0)=0, y'(0)=0)")
    t = p.data['x']
    assert expanded_exponentials((sp.exp(t) - 1)**2 * sp.exp(t) / 2, p, []) == sp.exp(3 * t) / 2 - sp.exp(2 * t) + sp.exp(t) / 2
    from gr.worked_series import beta_sum
    j = sp.Symbol('k', integer=True)
    for g, lo, v in (((-1)**(j + 1) / (2 * j - 1)**3, 1, sp.pi**3 / 32), ((-1)**j / (2 * j + 1), 0, sp.pi / 4), ((-1)**(j + 1) / (2 * j - 1)**2, 1, sp.Catalan)):
        steps, w = beta_sum(g, j, lo)
        assert w == v and "\\'" not in str(steps), (g, w)
    print('polish: coth for Im psi(1 + i a); ln|sec x + tan x|; sums of exponentials; steps for arctan(x)/x and Dirichlet beta')


if __name__ == '__main__':
    test()
    test_damaged()
    test_steps()
    test_mixed()
