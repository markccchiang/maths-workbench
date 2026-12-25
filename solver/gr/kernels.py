"""Integral transforms, as they are defined here:

  laplace    F(s)  = ∫_0^∞ f(x) e^{-s x} dx
  fourier    F(ξ)  = 1/√(2π) ∫_{-∞}^{∞} f(x) e^{i ξ x} dx
  fouriersin F_s(ξ) = √(2/π) ∫_0^∞ f(x) sin(ξ x) dx
  fouriercos F_c(ξ) = √(2/π) ∫_0^∞ f(x) cos(ξ x) dx
  mellin     f*(s) = ∫_0^∞ f(x) x^{s-1} dx
"""
import sympy as sp

oo = sp.oo
NAMES = {'laplace': 'Laplace transform', 'fourier': 'Fourier transform', 'fouriersin': 'Fourier sine transform',
         'fouriercos': 'Fourier cosine transform', 'mellin': 'Mellin transform', 'ilaplace': 'inverse Laplace transform'}


def kernel(kind, f, x, s):
    """(integrand, lower, upper) of the integral that defines the transform."""
    if kind == 'laplace':
        return f * sp.exp(-s * x), sp.Integer(0), oo
    if kind == 'fourier':
        return f * sp.exp(sp.I * s * x) / sp.sqrt(2 * sp.pi), -oo, oo
    if kind == 'fouriersin':
        return sp.sqrt(2 / sp.pi) * f * sp.sin(s * x), sp.Integer(0), oo
    if kind == 'fouriercos':
        return sp.sqrt(2 / sp.pi) * f * sp.cos(s * x), sp.Integer(0), oo
    if kind == 'mellin':
        return f * x**(s - 1), sp.Integer(0), oo
    raise ValueError(kind)
