"""How answers are written in LaTeX: a sum starts with a positive term where it has one, t - a rather than -a + t.

SymPy orders the terms of a sum by its own rule, which often puts a negative one first. Here the first positive term is
moved to the front; the order of the others is kept. A polynomial in one letter keeps its highest power first. A sum printed with order='none' keeps the order it was typed in.
Plain text (str) is left alone."""
from sympy.printing.latex import LatexPrinter

_ordered = LatexPrinter._as_ordered_terms


def _positive_first(self, expr, order=None):
    terms = _ordered(self, expr, order=order)
    if (order or self.order) == 'none' or len(terms) < 2 or not terms[0].could_extract_minus_sign():
        return terms
    if len(expr.free_symbols) == 1 and expr.is_polynomial() and expr.as_poly().degree() > 1:
        return terms                                            # -x^2 + 3x: highest power first, as usual
    i = next((j for j, t in enumerate(terms) if not t.could_extract_minus_sign()), None)
    return terms if i is None else [terms[i]] + terms[:i] + terms[i + 1:]


if getattr(LatexPrinter._as_ordered_terms, '__name__', '') != '_positive_first':
    LatexPrinter._as_ordered_terms = _positive_first
