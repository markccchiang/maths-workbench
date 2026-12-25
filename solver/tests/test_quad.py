"""The numerical integrator against known values, divergent integrals and hard cases."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mpmath as mp, sympy as sp
from gr.quad import Diverges, Unsure, integrate
x = sp.Symbol('x'); oo, pi, S = sp.oo, sp.pi, sp.S
J = sp.besselj
KNOWN = [
    (sp.exp(-x**2), 0, oo, sp.sqrt(pi)/2), (1/(1+x**2), -oo, oo, pi), (sp.sin(x)/x, 0, oo, pi/2),
    (sp.sin(x)**2/x**2, 0, oo, pi/2), (sp.cos(x**2), 0, oo, sp.sqrt(pi/8)), (sp.log(x), 0, 1, -1),
    (1/sp.sqrt(x), 0, 1, 2), (x**(-S(9)/10), 0, 1, 10), (J(0, x), 0, oo, 1), (J(1, 3*x)*J(1, 2*x)/x, 0, oo, S(1)/3),
    (sp.sin(3*x)*sp.cos(2*x)/x, 0, oo, pi/2), (sp.sin(x)/(x*(1+x**2)), 0, oo, pi/2*(1-sp.exp(-1))),
    (x**3/(sp.exp(x)-1), 0, oo, pi**4/15), (1/sp.sqrt(abs(x-1)), 0, 3, 2+2*sp.sqrt(2)), (sp.log(sp.sin(x)), 0, pi, -pi*sp.log(2)),
    (sp.cos(x)*sp.exp(-x/10), 0, oo, S(10)/101), (sp.sin(x)/sp.sqrt(x), 0, oo, sp.sqrt(pi/2)), (sp.sin(sp.sqrt(x))/x, 0, oo, pi),
    (x*sp.sin(x)/(1+x**2), 0, oo, pi/2*sp.exp(-1)), (1/(x*sp.log(x)**2), 2, oo, 1/sp.log(2)), (sp.cos(20*sp.sin(x)), 0, pi, pi*J(0, 20)),
    (sp.exp(-1/x**2)*sp.cos(x**3)/x**2, 0, 1, None), (1/sp.cosh(x), -oo, oo, pi), (x**50*sp.exp(-x), 0, oo, sp.factorial(50))]
for n in (3, 10, 25, 50, 75, 90, 97):      # slow decay and strong singular points together
    s = S(n)/101
    KNOWN += [(x**(s-1)/(1+x), 0, oo, pi/sp.sin(pi*s)), (x**(s-1)*(1-x)**(-s), 0, 1, pi/sp.sin(pi*s)), (sp.log(x)*x**(s-1)/(1+x), 0, oo, -pi**2*sp.cos(pi*s)/sp.sin(pi*s)**2),
              ((1+x**2)**(-s/2-S(1)/2), 0, oo, sp.sqrt(pi)*sp.gamma(s/2)/2/sp.gamma(s/2+S(1)/2)), (x**(s-1)*sp.cos(x), 0, oo, sp.gamma(s)*sp.cos(pi*s/2))]
for n in (12, 15, 20, 25):                   # waves on top of a slowly decaying part
    s = S(n)/10 + S(1)/77
    KNOWN += [(sp.sin(x)**2/x**s, 0, oo, -2**(s-2)*sp.gamma(1-s)*sp.cos(pi*(1-s)/2)), (J(0, x)**2/(1+x)**(s-1), 0, oo, None)]
for w in (S(1)/10, S(1)/1000, S(1)/10**5):   # narrow peaks, also inside an oscillating tail
    KNOWN += [(1/((x-S(37)/100)**2+w**2), 0, 1, (sp.atan(S(63)/100/w)+sp.atan(S(37)/100/w))/w),
              (sp.cos(x)/((x-S(5)/2)**2+w**2), -oo, oo, pi/w*sp.exp(-w)*sp.cos(S(5)/2))]
for w in (S(1)/5, S(3)/11, 2):               # low frequencies, where a wave is longer than the rest of the integrand
    KNOWN += [(x*sp.sin(w*x)/(x**2+S(1)/4)**2, 0, oo, pi*w/(4*S(1)/2)*sp.exp(-w/2)), (sp.cos(w*x)/(x**2+1)**2, 0, oo, pi/4*(1+w)*sp.exp(-w))]
BAD = [(1/x, 0, 1), (1/x, 1, oo), (1/(x-1), 0, 3), (1/(x-1)**2, 0, 3), (sp.sin(x), 0, oo), (sp.tan(x), 0, pi), (1/sp.sqrt(x), 1, oo),
       (sp.exp(x), 0, oo), (1/(x**2-2), 0, 3), (x*sp.sin(x), 0, oo), (1/sp.sin(x), 0, 1), (sp.cos(x)**2/x, 1, oo), (1/(x*sp.log(x)), 2, oo),
       (1/(x**2-3*x+S(9)/4), 0, 5), (sp.cot(x), 0, 1), (x/(1+x**2), -oo, oo)]
def test_known():
    miss = []
    for f, a, b, r in KNOWN:
        t = time.time()
        try: y, e = integrate(f, x, S(a), S(b))
        except (Unsure, Diverges) as z: miss.append((f, repr(z))); continue
        if r is not None: assert abs(y - mp.mpf(str(sp.N(r, 20)))) < max(1e-10, 30*e)*max(1, abs(y)), (f, y, sp.N(r), e)
        if time.time()-t > 5: print('slow', f, round(time.time()-t, 1))
    print('not settled:', miss); assert len(miss) <= 16
def test_divergent():
    for f, a, b in BAD:
        try: y = integrate(f, x, S(a), S(b))
        except (Unsure, Diverges) as z: continue
        assert False, (f, a, b, y)
def test_rotated():
    """The tail of a rational function times waves, taken up the complex plane: exact values, and the integrands it leaves alone."""
    import gr.quad as Q
    a, k = sp.Symbol('a', positive=True), sp.Symbol('k', positive=True)
    used = []
    old = Q.rotated
    Q.rotated = lambda *z: used.append(old(*z)) or used[-1]
    try:
        for f, v, r in ((sp.cos(k*x)/(x**2+a**2), {a: S(9)/5, k: S(94)/101}, pi/(2*a)*sp.exp(-a*k)), (x*sp.sin(k*x)/(x**2+a**2), {a: S(9)/5, k: S(94)/101}, pi/2*sp.exp(-a*k)),
                        (sp.sin(a*x)/x, {a: S(3)/7}, pi/2), (x**3*sp.sin(x)/(x**4+4), {}, pi/2*sp.exp(-1)*sp.cos(1)), (sp.cos(x)/((x-5)**2+1), {}, None)):
            del used[:]
            y, e = integrate(f, x, S(0), oo, v)
            assert any(u is not None for u in used), f
            if r is not None:
                assert abs(y - mp.mpf(str(sp.N(r.subs(v), 30)))) < 1e-15, (f, y)
        for f in (sp.sin(x)**2/x**2, sp.cos(x)/sp.sqrt(x+1), x*sp.sin(x)/(x+1)):
            del used[:]
            try:
                integrate(f, x, S(0), oo)
            except (Unsure, Diverges):
                pass
            assert all(u is None for u in used), f
    finally:
        Q.rotated = old
    print('quad: tails of rational functions times waves taken up the complex plane')
if __name__ == '__main__':
    test_known(); test_divergent(); test_rotated(); print('ok')
