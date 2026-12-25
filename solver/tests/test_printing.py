"""Answers in LaTeX start with a positive term where they have one: t - a, not -a + t. Polynomials in one letter keep their
highest power first, and a sum typed with order='none' keeps its order."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sympy as sp  # noqa: E402
import gr  # noqa: E402,F401  (installs the order)


def test():
    a, t, x = sp.symbols('a t x', positive=True)
    for e, want in ((t - a, 't - a'), ((t - a) * sp.Heaviside(t - a), r'\left(t - a\right) \theta\left(t - a\right)'), (1 - x, '1 - x'),
                    (sp.pi / 2 - a / 2, r'\frac{\pi}{2} - \frac{a}{2}'), (-x**2 + 3 * x, '- x^{2} + 3 x'), (-a - x, '- a - x'),
                    (x**2 - 2 * x + 1, 'x^{2} - 2 x + 1'), (1 - sp.exp(-x), '1 - e^{- x}')):
        assert sp.latex(e) == want, (e, sp.latex(e))
    assert sp.latex(sp.Add(-x, 4, evaluate=False), order='none') == '- x + 4'
    assert str(t - a) == '-a + t'                               # plain text is left alone
    print('printing: t - a, not -a + t')


if __name__ == '__main__':
    test()
