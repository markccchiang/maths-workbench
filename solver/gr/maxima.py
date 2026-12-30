"""Talk to Maxima, if it is installed: exact integration and an independent numerical rule (QUADPACK)."""
import glob
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time

import mpmath as mp
import sympy as sp

from . import plain
from .latex import Bad

WINDOWS = os.name == 'nt'


def find():
    """Where Maxima is: on the PATH, or where its installers put it. GR_MAXIMA=off leaves it out."""
    if os.environ.get('GR_MAXIMA') == 'off':
        return None
    if WINDOWS:
        places = [os.path.join((os.environ.get('SystemDrive') or 'C:') + os.sep, 'maxima-*', 'bin', 'maxima.bat')] + \
                 [os.path.join(os.environ.get(v) or 'C:\\Program Files', 'Maxima*', 'bin', 'maxima.bat') for v in ('ProgramFiles', 'ProgramFiles(x86)')]
    else:
        places = ['/opt/homebrew/bin/maxima', '/usr/local/bin/maxima']
    found = [f for g in places for f in sorted(glob.glob(g))]
    return shutil.which('maxima') or (found[-1] if found else None)


PATH = find()
OUT = {'exp': 'exp', 'log': 'log', 'sin': 'sin', 'cos': 'cos', 'tan': 'tan', 'cot': 'cot', 'sec': 'sec', 'csc': 'csc',
       'sinh': 'sinh', 'cosh': 'cosh', 'tanh': 'tanh', 'coth': 'coth', 'sech': 'sech', 'csch': 'csch', 'asin': 'asin',
       'acos': 'acos', 'atan': 'atan', 'asinh': 'asinh', 'acosh': 'acosh', 'atanh': 'atanh', 'Abs': 'abs', 'gamma': 'gamma',
       'erf': 'erf', 'erfc': 'erfc', 'besselj': 'bessel_j', 'bessely': 'bessel_y', 'besseli': 'bessel_i',
       'besselk': 'bessel_k', 'Ei': 'expintegral_ei', 'Si': 'expintegral_si', 'Ci': 'expintegral_ci', 'sign': 'signum',
       'uppergamma': 'gamma_incomplete', 'factorial': 'factorial', 'beta': 'beta', 'binomial': 'binomial', 'zeta': 'zeta', 'digamma': 'psi[0]', 'elliptic_k': 'elliptic_kc',
       'elliptic_e': 'elliptic_ec'}
BACK = {'gamma_incomplete': lambda a, z: sp.uppergamma(a, z), 'bessel_j': sp.besselj, 'bessel_y': sp.bessely,
        'bessel_i': sp.besseli, 'bessel_k': sp.besselk, 'expintegral_ei': sp.Ei, 'expintegral_si': sp.Si,
        'expintegral_ci': sp.Ci, 'expintegral_e': sp.expint, 'expintegral_e1': lambda z: sp.expint(1, z),
        'elliptic_kc': sp.elliptic_k, 'elliptic_ec': sp.elliptic_e, 'elliptic_f': sp.elliptic_f, 'elliptic_e': sp.elliptic_e,
        'signum': sp.sign, 'abs': sp.Abs, 'atan2': sp.atan2, 'gamma': sp.gamma, 'beta': sp.beta, 'zeta': sp.zeta,
        'factorial': sp.factorial, 'exp': sp.exp, 'acoth': sp.acoth, 'erf_generalized': None, 'polylog': sp.polylog,
        'polygamma': sp.polygamma, 'realpart': sp.re, 'imagpart': sp.im}

SHOW = 'if r#[] then print(concat("@@R","ES@@"),string(first(r)))'


class NoAnswer(Exception):
    pass


def write(e, names):
    """A SymPy expression in Maxima's notation; NoAnswer for anything Maxima has no name for."""
    w = lambda t: write(t, names)
    if e in names:
        return names[e]
    if e.is_Integer:
        return '(%d)' % e
    if e.is_Rational:
        return '(%d/%d)' % (e.p, e.q)
    C = {sp.pi: '%pi', sp.E: '%e', sp.EulerGamma: '%gamma', sp.oo: 'inf', -sp.oo: 'minf', sp.I: '%i'}
    if e in C:
        return C[e]
    if e.is_Add:
        return '(' + '+'.join(w(a) for a in e.args) + ')'
    if e.is_Mul:
        return '(' + '*'.join(w(a) for a in e.args) + ')'
    if e.is_Pow or isinstance(e, sp.exp):
        b, p = e.as_base_exp()
        return '(%s^%s)' % (w(b), w(p))
    if isinstance(e, sp.harmonic) and len(e.args) == 1:
        return '(psi[0](%s+1)+%%gamma)' % w(e.args[0])
    n = type(e).__name__
    if n in OUT and e.is_Function:
        return '%s(%s)' % (OUT[n], ','.join(w(a) for a in e.args))
    raise NoAnswer('no Maxima name for %s' % n)


class Back(plain.Reader):
    """Maxima's output; the same safe reader as for typed input, with Maxima's names."""
    names = {}

    def word(self, v):
        if v in self.names:
            return self.names[v]
        if v in BACK and BACK[v] and self.peek()[1] == '(':
            return BACK[v](*self.args())
        if v in plain.FUN or v in ('pi', 'e', 'i', 'EulerGamma'):
            return super().word(v)
        raise Bad('unknown Maxima name %s' % v)


def parse(t, names):
    t = re.sub(r'%gamma\b', 'EulerGamma', t)
    t = re.sub(r'\bli\[([^\]]+)\]\(', r'polylog(\1,', t)
    t = re.sub(r'\bpsi\[([^\]]+)\]\(', r'polygamma(\1,', t)
    t = re.sub(r'%(pi|e|i)\b', r'\1', t)
    if '%' in t or "'" in t:
        raise Bad('unfinished result')
    R = Back(plain.tokens(t))
    R.names = {m: s for s, m in names.items()}
    e = R.expr()
    if R.peek()[0] != 'end':
        raise Bad('unreadable result')
    return e


def talk(commands, names, probe, ints, seconds):
    """Run commands; answer Maxima's questions from the sample values. Returns what the commands print after @@RES@@."""
    if not PATH:
        raise NoAnswer('Maxima is not installed')
    p = start(int(seconds) + 2)
    out = queue.Queue()
    # a thread reads what Maxima writes, so the wait for it can have a time limit on every system (select() cannot wait
    # on a pipe on Windows)
    threading.Thread(target=pump, args=(p.stdout, out), daemon=True).start()
    stop, buf, asked = time.time() + seconds, '', 0
    # the last command is one statement, so nothing is left in the input to be taken as an answer
    text = 'display2d:false$ linel:100000$ %s (%s, print(concat("@@EN","D@@")))$\n' % (' '.join(commands[:-1]), commands[-1])
    try:
        p.stdin.write(text.encode())
        p.stdin.flush()
        while True:
            left = stop - time.time()
            try:
                got = out.get(timeout=left) if left > 0 else None
            except queue.Empty:
                got = None
            if got is None:
                raise NoAnswer('Maxima took too long')
            got = got.decode(errors='replace')
            if not got:
                raise NoAnswer('Maxima stopped')
            buf += got
            if '@@END@@' in buf:
                r = re.search(r'@@RES@@ *(.*)', buf)
                return r[1].strip() if r else ''
            q = re.search(r'Is\s+(.+?)\s+(positive, negative or zero|positive or negative|zero or nonzero|positive|an integer|equal to .+?)\s*\?\s*(?:Acceptable answers are.*)?$', buf.replace('\n', ' '))
            if q:
                asked += 1
                if asked > 12:
                    raise NoAnswer('too many questions')
                p.stdin.write((answer(q[1].split('Is ')[-1], q[2], names, probe, ints) + ';\n').encode())
                p.stdin.flush()
                buf = ''
    finally:
        stop_all(p)


def pump(f, out):
    """Pass on what Maxima writes, then b'' when it has stopped."""
    try:
        for b in iter(lambda: f.read1(65536), b''):
            out.put(b)
    except (OSError, ValueError):           # the pipe was closed under it
        pass
    out.put(b'')


def start(cpu):
    """Maxima, with a limit on its processor time where the system has one, stopped when the process that started it is.
    A solver process that runs out of time is killed, and its Maxima must not go on working (on Linux one takes 640 MB)."""
    kw = dict(stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=os.path.dirname(PATH) if WINDOWS else '/')
    if WINDOWS:
        kw['creationflags'] = subprocess.CREATE_NO_WINDOW
    else:
        kw['preexec_fn'] = lambda: limits(cpu)
        # no controlling terminal: started from one, SBCL asks its questions on /dev/tty, and never reads the answers sent down the pipe
        kw['start_new_session'] = True
    p = subprocess.Popen([PATH, '--very-quiet', '--no-init'], **kw)
    if WINDOWS:
        in_job(p)
    return p


if sys.platform.startswith('linux'):
    import ctypes
    import signal
    try:
        PRCTL = ctypes.CDLL(None, use_errno=True).prctl           # looked up here: nothing is loaded between fork and exec
    except (OSError, AttributeError):
        PRCTL = None
else:
    PRCTL = None


def limits(cpu):
    """In the new process, before Maxima starts."""
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    if PRCTL:
        # stopped when the thread that started it ends; talk() stops Maxima itself before that thread can end
        PRCTL(1, signal.SIGKILL)          # PR_SET_PDEATHSIG


JOB = []


def in_job(p):
    """Windows: Maxima and the Lisp it starts belong to a job that ends with this process."""
    try:
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL('kernel32', use_last_error=True)
        k.CreateJobObjectW.restype = wintypes.HANDLE
        k.OpenProcess.restype = wintypes.HANDLE
        if not JOB:
            class Basic(ctypes.Structure):
                _fields_ = [('a', ctypes.c_int64), ('b', ctypes.c_int64), ('LimitFlags', wintypes.DWORD), ('c', ctypes.c_size_t), ('d', ctypes.c_size_t),
                            ('e', wintypes.DWORD), ('f', ctypes.c_size_t), ('g', wintypes.DWORD), ('h', wintypes.DWORD)]

            class Extended(ctypes.Structure):
                _fields_ = [('Basic', Basic), ('io', ctypes.c_uint64 * 6), ('i', ctypes.c_size_t), ('j', ctypes.c_size_t), ('k', ctypes.c_size_t), ('l', ctypes.c_size_t)]
            job = k.CreateJobObjectW(None, None)
            info = Extended()
            info.Basic.LimitFlags = 0x2000                  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not job or not k.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info)):   # JobObjectExtendedLimitInformation
                return
            JOB.append(job)
        h = k.OpenProcess(0x0001 | 0x0100, False, p.pid)     # PROCESS_TERMINATE | PROCESS_SET_QUOTA
        if h:
            k.AssignProcessToJobObject(wintypes.HANDLE(JOB[0]), wintypes.HANDLE(h))
            k.CloseHandle(wintypes.HANDLE(h))
    except (OSError, AttributeError, ValueError):
        pass


def stop_all(p):
    """Stop Maxima. On Windows maxima.bat starts the Lisp that does the work as a child, so the whole tree is stopped."""
    if WINDOWS and p.poll() is None:
        subprocess.run(['taskkill', '/F', '/T', '/PID', str(p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    p.kill()
    p.wait()
    for f in (p.stdin, p.stdout):
        try:
            f.close()
        except OSError:
            pass


def answer(e, kind, names, probe, ints):
    from .numeric import value
    e = re.sub(r'\bg\d+\b', '1000', e)        # Maxima's own Laplace variable: large and positive
    kind = re.sub(r'\bg\d+\b', '1000', kind)
    try:
        x = parse(e, names)
        if kind == 'an integer':
            return 'yes' if x.is_integer else 'no'
        v = value(x - parse(kind[9:], names) if kind.startswith('equal') else x, probe)
        near = abs(v) < 1e-12
        if kind.startswith('equal'):
            return 'yes' if near else 'no'
        if kind == 'zero or nonzero':
            return 'zero' if near else 'nonzero'
        if kind == 'positive':
            return 'yes' if mp.re(v) > 0 and not near else 'no'
        return 'zero' if near else 'positive' if mp.re(v) > 0 else 'negative'
    except Exception:
        raise NoAnswer('a question that could not be answered')


def label(symbols):
    """Harmless names, so that a letter never clashes with a Maxima command."""
    return {s: 'zz%s' % 'abcdefghijklmnopqrstuvwxyz'[i] for i, s in enumerate(sorted(symbols, key=str)[:26])}


def integrate(f, x, a, b, conds, probe, seconds=20, kind='integral'):
    """Maxima's own integral or sum, as a SymPy expression. a and b are None for an indefinite integral."""
    S = f.free_symbols | {x} | (a.free_symbols | b.free_symbols if a is not None else set())
    names = label(S)
    if len(S) > 26:
        raise NoAnswer('too many letters')
    ops = {'>': '>', '<': '<', '>=': '>=', '<=': '<='}
    facts = []
    for c in conds:
        try:
            if c.rel_op in ops and c.free_symbols <= S:
                facts.append(write(c.lhs, names) + c.rel_op + write(c.rhs, names))
        except (NoAnswer, AttributeError):
            pass
    ints = [s for s in S if s.is_integer]
    cmd = ['assume(%s)$' % ','.join(facts)] if facts else []
    cmd += ['declare(%s,integer)$' % names[s] for s in ints]
    if kind == 'ilaplace':
        cmd.append('r:errcatch(ilt(%s,%s,%s)), ' % (write(f, names), write(x, names), write(b, names)) + SHOW)
    elif kind == 'laplace':
        cmd.append('r:errcatch(laplace(%s,%s,%s)), ' % (write(f, names), write(x, names), write(b, names)) + SHOW)
    elif kind == 'sum':
        cmd.append('load("simplify_sum")$')
        cmd.append('r:errcatch(simplify_sum(sum(%s,%s,%s,%s))), ' % tuple(write(e, names) for e in (f, x, a, b)) + SHOW)
    elif a is None:
        cmd.append('r:errcatch(integrate(%s,%s)), ' % (write(f, names), write(x, names)) + SHOW)
    else:
        cmd.append('r:errcatch(integrate(%s,%s,%s,%s)), ' % tuple(write(e, names) for e in (f, x, a, b)) + SHOW)
    line = talk(cmd, names, probe, ints, seconds)
    if not line or 'integrate(' in line or 'sum(' in line or 'ilt(' in line or 'laplace(' in line or 'lsum(' in line or 'inf' in line or 'limit(' in line or 'und' == line or 'ind' == line:
        raise NoAnswer('Maxima found no closed form')
    try:
        r = parse(line, names)
    except (Bad, TypeError, ValueError) as e:
        raise NoAnswer('unreadable result: %s' % e)
    if r.has(x) and kind not in ('indefinite',):
        raise NoAnswer('unfinished result')
    return r


def ask(S, conds, body, probe, seconds=20):
    """Run body(names), a Maxima expression; returns the text Maxima prints for its value, and the names used."""
    names = label(S)
    if len(S) > 26:
        raise NoAnswer('too many letters')
    facts = []
    for c in conds:
        try:
            if c.rel_op in ('>', '<', '>=', '<=') and c.free_symbols <= set(S):
                facts.append(write(c.lhs, names) + c.rel_op + write(c.rhs, names))
        except (NoAnswer, AttributeError):
            pass
    ints = [s for s in S if s.is_integer]
    cmd = ['assume(%s)$' % ','.join(facts)] if facts else []
    cmd += ['declare(%s,integer)$' % names[s] for s in ints]
    cmd.append('r:errcatch(%s), ' % body(names) + SHOW)
    return talk(cmd, names, probe, ints, seconds), names


def number(f, x, a, b, v, seconds=8, split=True):
    """The integral by Maxima's QUADPACK rules, with the letters replaced by numbers. Returns (value, error)."""
    f, a, b = (sp.sympify(e).subs(v) for e in (f, a, b))
    if f.has(sp.I) and a.is_extended_real and b.is_extended_real:
        # QUADPACK takes real functions only: the real and imaginary parts, e^(ikx) as cos(kx) + i sin(kx), each with its own rule
        X = sp.Symbol('X_', real=True)
        u, w = (sp.expand(q).subs(X, x) for q in sp.expand(f.subs(x, X).rewrite(sp.cos)).as_real_imag())
        if u.has(sp.I, sp.re, sp.im, sp.arg) or w.has(sp.I, sp.re, sp.im, sp.arg):
            raise NoAnswer('no reliable number')
        y1, e1 = number(u, x, a, b, {}, seconds, split) if u != 0 else (mp.mpf(0), mp.mpf(0))
        y2, e2 = number(w, x, a, b, {}, seconds, split) if w != 0 else (mp.mpf(0), mp.mpf(0))
        return mp.mpc(y1, y2), e1 + e2
    if a == -sp.oo and b == sp.oo:
        y1, e1 = number(f, x, sp.Integer(0), b, {}, seconds)
        y2, e2 = number(f.subs(x, -x), x, sp.Integer(0), b, {}, seconds)
        return y1 + y2, e1 + e2
    if a == -sp.oo:
        return number(f.subs(x, -x), x, -b, sp.oo, {}, seconds)
    names = label({x})
    w = lambda e: write(e, names)
    waves = [t for t in f.atoms(sp.sin, sp.cos) if t.has(x)]
    if b == sp.oo:
        call = None
        for t in waves:                              # one wave sin(wx) or cos(wx): the rule made for Fourier integrals
            om = sp.diff(t.args[0], x)
            g = f / t
            if len(waves) == 1 and not om.has(x) and t.args[0].subs(x, 0) == 0 and not g.has(sp.sin, sp.cos):
                if split:                             # the Fourier rule wants a smooth start
                    y1, e1 = number(f, x, a, a + 1, {}, seconds)
                    y2, e2 = number(f, x, a + 1, b, {}, seconds, False)
                    return y1 + y2, e1 + e2
                call = "quad_qawf(%s,%s,%s,%s,'%s,'epsabs=1e-10,'limlst=400,'limit=2000)" % (w(g), w(x), 'float(%s)' % w(a), 'float(%s)' % w(om), type(t).__name__)
        call = call or 'quad_qagi(%s,%s,float(%s),inf,\'epsrel=1e-11)' % (w(f), w(x), w(a))
    else:
        call = 'quad_qags(%s,%s,float(%s),float(%s),\'epsrel=1e-11)' % (w(f), w(x), w(a), w(b))
    out = talk(['r:errcatch(%s), ' % call + SHOW], names, {}, [], seconds)
    m = re.search(r'\[\s*(-?[\d.]+(?:[eE][-+]?\d+)?)\s*,\s*([\d.]+(?:[eE][-+]?\d+)?)\s*,\s*\d+\s*,\s*(\d+)\s*\]', out)
    if not m or m[3] != '0':
        raise NoAnswer('no reliable number')
    return mp.mpf(m[1]), mp.mpf(m[2])
