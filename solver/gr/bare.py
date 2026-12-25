"""Problems typed without a command:  x^2=4,  x^2-3*x+2>0,  x+y=10, x-y=2,  y''+y=0, y(0)=1  and the same in LaTeX.
They are turned into solve(...) or dsolve(...), so everything after that is the same."""
import re

import sympy as sp

from . import latex, plain
from .latex import Bad

REL = re.compile(r'(<=|>=|=<|=>|≤|≥|<|>|=)')
TEX = [(r'\\(?:leqslant|leq|le)(?![A-Za-z])', '<='), (r'\\(?:geqslant|geq|ge)(?![A-Za-z])', '>='), (r'\\lt(?![A-Za-z])', '<'), (r'\\gt(?![A-Za-z])', '>'),
       (r'\\(?:quad|qquad|displaystyle|,|;|!)', ' '), (r'\\(?:text|mathrm)\s*\{\s*(and|or)?\s*\}', r' '), (r'\\begin\{(?:cases|aligned|align\*?)\}|\\end\{(?:cases|aligned|align\*?)\}', ' ')]


def from_latex(t):
    """A LaTeX equation, inequality or system in plain notation, or None."""
    if re.search(r'\\(?:int|iint|oint|sum|prod|lim|begin\{[bpv]?matrix|mathcal)', t):
        return None
    if re.search(r'\\neq?(?![A-Za-z])', t):
        raise Bad('please type an equation with =, or an inequality with <, >, <= or >=')
    if not (REL.search(t) or re.search(r'\\(?:le|ge|lt|gt)', t)):
        return None
    for a, b in TEX:
        t = re.sub(a, b, t)
    t = t.replace('&', ' ')
    out = []
    for q in re.split(r'\\\\|,(?![^{}()]*[})])', t):
        if not q.strip(' .'):
            continue
        s = REL.split(q.strip(' .'))
        if len(s) < 3 or not all(z.strip() for z in s[::2]):
            raise Bad('cannot read this as an equation or inequality: %s' % q.strip())
        out.append(''.join(z if i % 2 else side(z) for i, z in enumerate(s)))
    return ', '.join(out)


def side(z):
    if "'" in z or r'\prime' in z or 'mathrm{d}' in z:
        raise Bad("please type differential equations in plain notation, such as  y''+y=0")
    e = latex.read(z)
    t = re.sub(r'\bAbs\b', 'abs', re.sub(r'\bI\b(?!\()', 'i', sp.sstr(e)))
    if sp.simplify(plain.read(t) - e) != 0:
        raise Bad('cannot read %s' % z.strip())
    return t


def command(t):
    """The same problem with its command, or None when this is no bare equation or inequality."""
    from .reader import is_latex, split_conditions
    from .types.integral import _commas
    if is_latex(t) or r'\\' in t:
        t = from_latex(t)
        if t is None:
            return None
    body, words = split_conditions(t)
    if not REL.search(body):
        return None
    if '!=' in body or '≠' in body:
        raise Bad('please type an equation with =, or an inequality with <, >, <= or >=')
    tail = ' for ' + words if words else ''
    if re.search(r"[A-Za-z]\s*'", body):
        return differential(body, tail)
    parts = [q for q in re.split(r';|\band\b', body) for q in _commas(q) if q.strip()]
    if not all(REL.search(q) for q in parts):
        return None
    letters = set()
    for q in parts:
        for z in REL.split(q)[::2]:
            if not z.strip():
                raise Bad('one side of %s is empty' % q.strip())
            letters |= plain.read(z).free_symbols
    letters = sorted(letters, key=str)
    if not letters:
        raise Bad('there is no unknown to solve for')
    strict = any(re.search('[<>≤≥]', q) for q in parts)
    if len(parts) > 1 and not strict:
        if len(letters) == len(parts) or len(letters) < len(parts) and len(letters) > 1:
            return 'solve([%s], [%s])%s' % (', '.join(parts), ', '.join(map(str, letters)), tail)
        xs = [s for s in letters if str(s) in 'xyzuvw'][:len(parts)]
        if len(letters) > len(parts) and len(xs) == len(parts):
            return 'solve([%s], [%s])%s' % (', '.join(parts), ', '.join(map(str, xs)), tail)
        raise Bad('please say which letters are the unknowns, as in  solve([x+y=a, x-y=b], [x, y])')
    x = letters[0] if len(letters) == 1 else next((s for c in 'xyzt' for s in letters if str(s) == c), None)
    if x is None:
        raise Bad('please say which letter is the unknown, as in  solve(a*x=b, x)')
    if strict and any(not re.search('[<>≤≥]', q) for q in parts):
        raise Bad('please type either equations or inequalities, not both together')
    if strict and {'x', 'y'} == {str(s) for s in letters}:         # a region in the plane
        return 'solve([%s], [x, y])%s' % (', '.join(parts), tail)
    return 'solve(%s, %s)%s' % ('[%s]' % ', '.join(parts) if len(parts) > 1 else parts[0], x, tail)


def differential(body, tail):
    """y''+y=0, y(0)=1: the letters with primes are the functions, of t when t appears or x is itself one, of x otherwise."""
    from .types.integral import _commas
    parts = [q.strip() for q in _commas(body) if q.strip()]
    start = re.compile(r"\s*([A-Za-z])\s*('*)\s*\((?!\s*[xt]\s*\))[^()]*\)\s*=")
    eqs, ics = [q for q in parts if not start.match(q)], [q for q in parts if start.match(q)]
    names = list(dict.fromkeys(re.findall(r"(?<![A-Za-z])([A-Za-z])\s*'", ' '.join(eqs))))
    if not eqs or not names:
        return None
    eqs = [re.sub(r"(?<![A-Za-z])(%s)\s*('+)\s*\(\s*[A-Za-z]\s*\)" % '|'.join(names), r'\1\2', q) for q in eqs]      # y'(x) as y'
    eqs = [re.sub(r"(?<![A-Za-z])(%s)\s*\(\s*[A-Za-z]\s*\)" % '|'.join(names), r'\1', q) for q in eqs]
    used = set(re.findall(r'(?<![A-Za-z])([A-Za-z])(?![A-Za-z])', ' '.join(eqs)))
    v = 't' if 'x' in names or 't' in used and 'x' not in used else 'x'
    if v in names:
        raise Bad("please name the function and its variable, as in  dsolve(x''+x=0, x(t))")
    funs = ', '.join('%s(%s)' % (n, v) for n in names)
    many = len(eqs) > 1
    return 'dsolve(%s, %s%s)%s' % ('[%s]' % ', '.join(eqs) if many else eqs[0], '[%s]' % funs if many else funs, ''.join(', ' + q for q in ics), tail)
