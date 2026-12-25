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
