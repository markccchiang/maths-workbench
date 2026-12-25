"""Problems, answers and problem types. A new kind of problem is added by registering a ProblemType."""
from dataclasses import dataclass, field

import sympy as sp

from . import extras


@dataclass
class Problem:
    type: str
    text: str
    data: dict                              # what the type needs, e.g. f, x, a, b
    letters: list = field(default_factory=list)
    conditions: list = field(default_factory=list)
    assumed: list = field(default_factory=list)    # conditions the reader added, to be shown
    fixed: list = field(default_factory=list)      # letters given a value, as in  for a=b

    def latex(self):
        return TYPES[self.type].latex(self)

    def __getstate__(self):                 # sent to each engine's process
        s = dict(self.__dict__)
        s['conditions'], s['assumed'] = [held(c) for c in self.conditions], [held(c) for c in self.assumed]
        return s

    def __setstate__(self, s):
        s = dict(s)
        s['conditions'], s['assumed'] = [unheld(c) for c in s['conditions']], [unheld(c) for c in s['assumed']]
        self.__dict__.update(s)


def held(c):
    """A condition in a form that comes back as it was: unpickled, 0 < x for a positive x would become True."""
    return ('rel', type(c), c.lhs, c.rhs) if isinstance(c, sp.core.relational.Relational) else ('as is', c)


def unheld(t):
    return t[1](t[2], t[3], evaluate=False) if t[0] == 'rel' else t[1]


@dataclass
class Answer:
    value: sp.Expr
    engine: str
    conditions: list = field(default_factory=list)
    entry: str = ''                         # table entry used
    steps: list = field(default_factory=list)


@dataclass
class ProblemType:
    name: str
    read: object                            # (parts of the input) -> Problem
    latex: object                           # Problem -> LaTeX
    checker: object                         # Problem -> object with .check(Answer) -> Verdict
    engines: list = field(default_factory=list)


@dataclass
class Verdict:
    level: str                              # 'twice', 'yes', 'partial', 'no', 'wrong'
    reason: str = ''
    samples: list = field(default_factory=list)   # [(values, calculated, answer)]
    second: str = ''                        # what confirmed it the second time
    note: str = ''                          # something the reader of the answer should know


TYPES = {}


def register(t):
    t.engines = extras.first(t.name) + t.engines       # extra engines are asked first
    TYPES[t.name] = t
    return t
