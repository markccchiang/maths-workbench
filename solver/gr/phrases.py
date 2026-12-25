"""Problems asked in plain words, turned into the command the solver reads:

    integral of x^3/(e^x-1) from 0 to infinity      ->  int(x^3/(e^x-1), x, 0, oo)
    antiderivative of x^2 sin x                     ->  int(x^2 sin x, x)
    laplace transform of t sin(at)                  ->  laplace(t sin(at), t, s)
    solve y''+2y'+5y=0 with y(0)=1 and y'(0)=-1     ->  y''+2y'+5y=0, y(0)=1, y'(0)=-1
    limit of sin(x)/x as x -> 0                     ->  limit(sin(x)/x, x, 0)

Fixed rules only (no AI): a phrase that fits none of them is left to the other readers. Words that only a phrase would hold
(from, of, integral, ...) with no rule that fits give a message showing the commands, rather than a guess at x*f*r*o*m.
"""
import re

from . import plain
from .latex import Bad

FILL = re.compile(r"^\s*(?:please\s+)?(?:(?:find|compute|calculate|evaluate|work\s+out|determine|give(?:\s+me)?|show(?:\s+me)?|what\s+is|what's)\s+)?(?:the\s+|an?\s+)?", re.I)
COND = re.compile(r'\s*(?:[,;]\s*|\s+)(?:(?:for|where|when|assuming|if|given|with)\s+)?(?=[A-Za-z]\w*\s*(?:is\s+)?(?:real|positive|negative|>|<|≥|≤|>=|<=|an?\s+(?:positive\s+|negative\s+)?(?:integer|real)))(.*)$', re.I)
WORDY = re.compile(r'\b(?:from|of|the|integral|integrate|antiderivative|primitive|derivative|differentiate|transform|between|approaches|tends|find|compute|calculate|evaluate|what|please)\b', re.I)
ORDINAL = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5}


def value(t):
    """A limit or end point in words: infinity, minus infinity, pi."""
    t = t.strip().rstrip('.?')
    t = re.sub(r'^(?:minus|negative)\s+', '-', t, flags=re.I)
    t = re.sub(r'(?i)\b(?:infinity|infinite|inf)\b|∞', 'oo', t)
    return t.replace('π', 'pi').strip()


def variable(f, prefer=('x', 't'), avoid=()):
    """The variable of f: one named in prefer that f holds, else its only letter, else x."""
    try:
        names = sorted(str(s) for s in plain.read(f).free_symbols)
    except Exception:
        names = []
    names = [n for n in names if n not in avoid]
    for p in prefer:
        if p in names:
            return p
    if len(names) == 1:
        return names[0]
    for p in ('x', 't', 'y', 'z', 'u', 's'):
        if p in names:
            return p
    return prefer[0]


def letters(f):
    try:
        return {str(q) for q in plain.read(f).free_symbols}
    except Exception:
        return set()


def conditions(t):
    """The phrase and what is said about its letters: 'sin(ax)/x ..., a real' -> ('sin(ax)/x ...', ' for a real')."""
    m = COND.search(t)
    if not m or m.start() == 0:
        return t, ''
    words = []
    for c in re.split(r',|;|\band\b', m[1]):
        c = re.sub(r'\bis\s+', '', c.strip(), flags=re.I)
        c = re.sub(r'^(\w+)\s+(?:an?\s+)?positive(?:\s+(?:number|real))?$', r'\1>0', c, flags=re.I)
        c = re.sub(r'^(\w+)\s+(?:an?\s+)?negative(?:\s+(?:number|real))?$', r'\1<0', c, flags=re.I)
        c = re.sub(r'^(\w+)\s+an?\s+', r'\1 ', c)
        if c:
            words.append(c)
    return t[:m.start()], (' for ' + ', '.join(words)) if words else ''


def dvar(f):
    """'f dx' or 'f with respect to x' -> (f, 'x'); else (f, None)."""
    m = re.match(r'^(.*?)\s*(?:,?\s*(?:with\s+respect\s+to|w\.?r\.?t\.?)\s+([A-Za-z])|\s+d\s*([A-Za-z]))\s*$', f, re.I | re.S)
    if m and m[1].strip():
        return m[1].strip(), (m[2] or m[3])
    return f.strip(), None


LINE = r'(?:equations?\s+of\s+(?:the\s+)?)?'
CURVE_OPS = [(LINE + r'tangent\s+plane', 'tangentplane'), (LINE + r'tangent(?:\s+line)?(?=\s+(?:of|to)\b)', 'tangentline'),
             (LINE + r'normal\s+plane', 'normalplane'), (LINE + r'osculating\s+plane', 'osculatingplane'),
             (LINE + r'rectifying\s+plane', 'rectifyingplane'), (LINE + r'binormal\s+line|' + LINE + r'binormal(?=\s+(?:of|to)\b)', 'binormalline'),
             (LINE + r'(?:principal\s+)?normal\s+line|' + LINE + r'(?:principal\s+)?normal(?=\s+(?:of|to)\b)', 'normalline'),
             (r'(?:centre|center)\s+of\s+curvature', 'curvaturecentre'), (LINE + r'(?:circle\s+of\s+curvature|osculating\s+circle)', 'osculatingcircle'),
             (r'evolute', 'evolute'),
             (r'radius\s+of\s+curvature', 'curvatureradius'), (r'curvature', 'curvature'), (r'torsion', 'torsion'),
             (r'(?:unit\s+)?tangent(?:\s+vector)?', 'tangent'), (r'(?:principal\s+|unit\s+)+normal(?:\s+vector)?', 'normal'),
             (r'(?:unit\s+)?binormal(?:\s+vector)?', 'binormal'), (r'frenet(?:\s+frame)?|tnb\s+frame', 'frenet')]


def curve_of(c):
    """'y = x^3', '[cos t, sin t, t]', 'x = cos t, y = sin t, z = t' or 'x^2 + y^2 = 4' as the curve's part of a command, and its variable."""
    c = re.sub(r'^(?:the\s+)?(?:curve|graph|line|parabola|ellipse|hyperbola|circle|helix|surface|sphere|paraboloid|cone|ellipsoid)\s+(?:of\s+)?', '', c.strip(), flags=re.I).strip()
    E = re.split(r'\s*,\s*|\s+and\s+', c)
    if len(E) == 2 and all(q.count('=') == 1 for q in E) and any(set(letters(q.split('=')[1])) & set('xyz') for q in E):
        return '[%s, %s]' % tuple(E), None                   # where two surfaces meet
    P = re.findall(r'\b([xyz])\s*=\s*([^,=]+?)(?=,\s*[xyz]\s*=|\s+and\s+[xyz]\s*=|$)', c)
    if len(P) >= 2 and [p[0] for p in P] == ['x', 'y', 'z'][:len(P)]:
        C = [p[1].strip() for p in P]
        return '[%s]' % ', '.join(C), variable(' '.join(C), ('t', 's', 'u'))
    m = re.match(r'^[\[(](.+)[\])]$', c)
    if m and ',' in m[1]:
        return '[%s]' % m[1], variable(m[1], ('t', 's', 'u'))
    m = re.match(r'^y\s*=\s*([^=]+)$', c)
    if m and 'y' not in letters(m[1]):
        return m[1].strip(), variable(m[1])
    if c.count('=') == 1:
        return c, None
    if '=' not in c:
        return c, variable(c)
    return None, None


def curve(s, tail):
    I = re.I | re.S
    m = re.match(r'^(?:the\s+)?(?:arc\s+)?length\s+of\s+(?:the\s+)?(?:arc\s+of\s+)?(.+?)\s+(?:from|between)\s+(?:[a-z]\s*=\s*)?(.+?)\s+(?:to|and)\s+(?:[a-z]\s*=\s*)?(.+)$', s, I)
    if m and re.match(r'^(?:the\s+)?(?:arc\s+)?length\b', s, I):
        C, v = curve_of(m[1])
        if C and v and '=' not in C:
            return 'arclength(%s, %s, %s, %s)%s' % (C, v, value(m[2]), value(m[3]), tail)
        raise Bad('for an arc length, give the curve as y = f(x) or by a parameter, as in  arclength([t^2, t^3], t, 0, 2)')
    for w, op in CURVE_OPS:
        m = re.match(r'^(?:the\s+)?(?:%s)\s+(?:of|to)\s+(.+?)(?:\s+at\s+(?:the\s+)?(?:point\s+|vertex\s+|origin)?(.*))?$' % w, s, I)
        if not m:
            continue
        C, v = curve_of(m[1])
        if not C:
            return None
        at = (m[2] or '').strip()
        if re.match(r'^(?:the\s+)?origin$', at, I) or m[0].lower().rstrip().endswith('origin') and not at:
            at = '(0, 0)' if v is None else '0'
        at = re.sub(r'^[a-z]\s*=\s*|^[A-Z]\s*(?=\()', '', at)
        if v is None:                                       # an equation in x and y: the point is a pair
            if at and not re.match(r'^[\[(].+,.+[\])]$', at):
                return None
            return '%s(%s%s)%s' % (op, C, ', [%s]' % at[1:-1] if at else '', tail)
        if re.match(r'^[\[(].+,.+[\])]$', at):                  # the point by its coordinates
            return '%s(%s, %s, [%s])%s' % (op, C, v, at[1:-1], tail)
        return '%s(%s, %s%s)%s' % (op, C, v, ', ' + value(at) if at else '', tail)
    return None


def phrase(text):
    """The command for a problem asked in words, or None."""
    t = text.strip()
    if '\\' in t and not re.match(r'\s*(?:L|\\mathcal\{L\})\s*[{\[]', t):
        return None                                        # LaTeX has its own reader
    if not re.search(r'[A-Za-z]{3,}\s|^\s*L\s*[{\[]', t) or re.match(r'^[A-Za-z_]+\s*\(.*\)\s*(?:for\b.*)?$', t, re.S):
        return None
    t = re.sub(r'[?]+\s*$', '', t)
    s = FILL.sub('', t, count=1)
    s, tail = conditions(s)
    s = s.strip().rstrip('.')
    I = re.I | re.S

    # solve an equation (or a differential equation with starting values): the bare form, read by bare.command
    m = re.match(r'^solve\s+(?:for\s+([A-Za-z])\s*:?\s+)?(.+)$', s, I)
    if m and '=' in m[2]:
        body = re.sub(r'\s*(?:,\s*)?\b(?:with|where|given|if|and)\b\s*', ', ', m[2]).strip(' ,')
        return body + tail

    # transforms
    m = re.match(r'^(?:inverse\s+laplace(?:\s+transform)?|laplace\s+inverse)\s+of\s+(.+)$', s, I)
    if m:
        f, v = dvar(m[1])
        v = v or variable(f, ('s', 'p'))
        return 'ilaplace(%s, %s, %s)%s' % (f, v, 't' if v != 't' else 'x', tail)
    m = re.match(r'^laplace(?:\s+transform)?\s+of\s+(.+)$', s, I) or re.match(r'^(?:L|\\mathcal\{L\})\s*[{\[](.+)[}\]]$', s, re.S)
    if m:
        f, v = dvar(m[1])
        v = v or variable(f, ('t', 'x'), avoid=('s',))
        return 'laplace(%s, %s, %s)%s' % (f, v, 'p' if 's' in letters(f) else 's', tail)
    m = re.match(r'^(?:(cosine|cos|sine|sin)\s+)?fourier(?:\s+(cosine|cos|sine|sin))?\s+transform\s+of\s+(.+)$', s, I)
    if m:
        k = (m[1] or m[2] or '').lower()
        f, v = dvar(m[3])
        return '%s(%s, %s, k)%s' % ('fouriercos' if k.startswith('cos') else 'fouriersin' if k.startswith('sin') else 'fourier', f, v or variable(f, ('x', 't'), avoid=('k',)), tail)
    m = re.match(r'^mellin\s+transform\s+of\s+(.+)$', s, I)
    if m:
        f, v = dvar(m[1])
        return 'mellin(%s, %s, s)%s' % (f, v or variable(f, ('x', 't'), avoid=('s',)), tail)

    # curves: curvature, torsion, T, N, B, arc length
    got = curve(s, tail)
    if got:
        return got

    # integrals: with limits, then without
    m = re.match(r'^(?:definite\s+|improper\s+)?(?:integral|integrate|integration)(?:\s+of)?\s+(.+?)\s+(?:from|between)\s+(.+?)\s+(?:to|and)\s+(.+)$', s, I)
    if m:
        f, v = dvar(m[1])
        b, v2 = dvar(m[3])
        v = v or v2 or variable(f)
        return 'int(%s, %s, %s, %s)%s' % (f, v, value(m[2]), value(b), tail)
    m = (re.match(r'^(?:indefinite\s+integral|integral|anti-?derivative|primitive)\s+of\s+(.+)$', s, I)
         or re.match(r'^integrate\s+(.+)$', s, I))
    if m:
        f, v = dvar(m[1])
        return 'int(%s, %s)%s' % (f, v or variable(f), tail)

    # derivatives
    m = (re.match(r'^(?:(first|second|third|fourth|fifth|\d+)(?:st|nd|rd|th)?\s+)?derivative\s+of\s+(.+)$', s, I)
         or re.match(r'^()differentiate\s+(.+)$', s, I))
    if m:
        f, v = dvar(m[2])
        n = ORDINAL.get((m[1] or '').lower()) or (int(m[1]) if (m[1] or '').isdigit() else 1)
        return 'diff(%s, %s%s)%s' % (f, v or variable(f), ', %d' % n if n > 1 else '', tail)

    # limits
    arrow = r'\s*(?:->|→|approaches|tends\s+to|goes\s+to|to)\s*'
    m = re.match(r'^limit\s+of\s+(.+?)\s+(?:as|when)\s+([A-Za-z])' + arrow + r'(.+)$', s, I)
    if m:
        return 'limit(%s, %s, %s)%s' % (m[1], m[2], value(m[3]), tail)
    m = re.match(r'^limit\s+(?:as|when)\s+([A-Za-z])' + arrow + r'(.+?)\s+of\s+(.+)$', s, I)
    if m:
        return 'limit(%s, %s, %s)%s' % (m[3], m[1], value(m[2]), tail)

    # sums
    m = re.match(r'^sum\s+of\s+(.+?)\s+(?:for|from)\s+([A-Za-z])\s*=\s*(.+?)\s+to\s+(.+)$', s, I)
    if m:
        return 'sum(%s, %s, %s, %s)%s' % (m[1], m[2], value(m[3]), value(m[4]), tail)

    # Taylor series
    m = re.match(r'^taylor(?:\s+series|\s+expansion|\s+polynomial)?\s+of\s+(.+?)(?:\s+(?:at|about|around|near)\s+([A-Za-z])?\s*=?\s*(\S+?))?(?:\s+(?:up\s+)?to\s+(?:order\s+|degree\s+)?(?:x\^)?(\d+))?$', s, I)
    if m:
        f = m[1]
        v = m[2] or variable(f)
        return 'taylor(%s, %s, %s, %s)%s' % (f, v, value(m[3] or '0'), m[4] or '6', tail)

    # plots
    m = re.match(r'^(?:plot|draw|graph|sketch)\s+(?:the\s+)?(?:graph\s+of\s+|function\s+)?(.+?)(?:\s+(?:from|for\s+[A-Za-z]\s+from)\s+(.+?)\s+to\s+(.+))?$', s, I)
    if m and not re.match(r'^\(.*\)$', m[1]):
        f = m[1]
        v = variable(f)
        return 'plot(%s, %s%s)%s' % (f, v, ', %s, %s' % (value(m[2]), value(m[3])) if m[2] else '', tail)

    # simplify, factor, expand
    m = re.match(r'^(simplify|factor|factorise|factorize|expand)\s+(.+)$', s, I)
    if m:
        return '%s(%s)%s' % ({'factorise': 'factor', 'factorize': 'factor'}.get(m[1].lower(), m[1].lower()), m[2], tail)

    # last: 'f from a to b' with no word before it is a definite integral
    m = re.match(r'^(.+?)\s+from\s+(.+?)\s+to\s+(.+)$', s, I)
    if m and not re.match(r'^(?:sum|plot|draw|graph|sketch|limit|taylor|derivative|solve)\b', s, I):
        f, v = dvar(m[1])
        b, v2 = dvar(m[3])
        return 'int(%s, %s, %s, %s)%s' % (f, v or v2 or variable(f), value(m[2]), value(b), tail)

    if WORDY.search(text):
        raise Bad('could not read this as a problem. Type it as a command, such as  int(x^3/(exp(x)-1), x, 0, oo),  int(x^2*sin(x), x),  '
                  "laplace(t*sin(a*t), t, s),  diff(x^3, x),  limit(sin(x)/x, x, 0)  or  y''+y=0, y(0)=1;  or in words, such as  "
                  'integral of x^2 from 0 to 1,  laplace transform of t sin(at)  or  derivative of x^3')
    return None
