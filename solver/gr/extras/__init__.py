"""Extra engines, added by putting a package in this folder. The solver needs none of them.

Each package here whose __init__.py defines ADDON is used: its engines are asked alongside the solver's own, and their
answers are checked in the same way, with numbers. Keep __init__.py light; load what is heavy inside the functions.
ADDON is a dict; every key but name is optional:

  name       a short name, reported by /api/ping
  edition    the name of the edition this add-on makes, reported by /api/ping instead of 'open'
  engines    {engine name: (module, the words for it on the page)}; the module has run(problem, seconds), which yields
             Answers, like gr/engines/*.py, and optionally entries(kind), which loads what it needs before a problem comes
  types      {problem type: [engine names]}: these engines are asked first for problems of that type, in this order
  preferred  engine names whose answers are shown rather than another checked answer of the same length
  convert    engine names whose values are turned into SymPy's own functions (gr.fns.to_sympy) before worked steps
  hooks      {name: function}, any of:
               cite(text, value) -> str      where a standard result used in a worked step can be found, or ''
               values(problem) -> [value]    proposed values of an ordinary integral, for double and triple integrals
               warm(kind)                    loads what values() needs, before a problem comes
               ready() -> str or None        what must be made first before the solver can start, or None
               cases(kind) -> list or None   known results of that kind, which the tests damage and expect refused
               quick()                       the add-on's own quick tests, run by tests/quick.py

An Answer can say where it comes from in its entry field: the page then shows that reference instead of the engine.
"""
import importlib
import pkgutil
from pathlib import Path

ADDONS = []
for _m in sorted(pkgutil.iter_modules([str(Path(__file__).parent)]), key=lambda m: m.name):
    if _m.ispkg:
        _a = getattr(importlib.import_module(__name__ + '.' + _m.name), 'ADDON', None)
        if _a:
            ADDONS.append(_a)

ENGINES = {n: e[0] for a in ADDONS for n, e in a.get('engines', {}).items()}       # engine name -> module
NAMES = {n: e[1] for a in ADDONS for n, e in a.get('engines', {}).items()}         # engine name -> words on the page
PREFERRED = {n for a in ADDONS for n in a.get('preferred', ())}
CONVERT = {n for a in ADDONS for n in a.get('convert', ())}
EDITION = next((a['edition'] for a in ADDONS if 'edition' in a), 'open')


def first(kind):
    """The extra engines for problems of this type, to be asked before the solver's own."""
    return [n for a in ADDONS for n in a.get('types', {}).get(kind, ())]


def hooks(name):
    """The add-ons' functions of this name."""
    return [a['hooks'][name] for a in ADDONS if name in a.get('hooks', {})]


def names():
    return [a['name'] for a in ADDONS]
