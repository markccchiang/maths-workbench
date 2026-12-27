"""A maths solver that combines computer algebra, its own methods and numerical checks."""

from . import printing  # noqa: E402,F401  (t - a, not -a + t, in every answer and step)
from . import manual_guard  # noqa: E402,F401  (a time limit does not leave SymPy's integrator refusing integrals)
