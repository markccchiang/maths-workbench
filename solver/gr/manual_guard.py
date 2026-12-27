"""SymPy's step-by-step integrator marks each integral it is working on, so that a loop stops, and removes the mark when it is done.
When a time limit stops it half-way the marks stay, and every later try of those integrals in the same process says "not known".
Here the marks a stopped call made are taken away again."""

from sympy.integrals import manualintegrate as MI

_steps = MI.integral_steps


def integral_steps(integrand, symbol, **options):
    key = integrand.xreplace({symbol: MI._cache_dummy})
    new = key not in MI._integral_cache
    try:
        return _steps(integrand, symbol, **options)
    except BaseException:
        if new and key in MI._integral_cache and MI._integral_cache[key] is None:
            del MI._integral_cache[key]
        raise


integral_steps.__doc__ = _steps.__doc__
if getattr(MI.integral_steps, '__module__', '') != __name__:
    MI.integral_steps = integral_steps         # the calls inside SymPy look the name up in its module, so they meet this one too
