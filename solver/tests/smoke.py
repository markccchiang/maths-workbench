"""A shorter test that needs no Maxima, for systems where the solver does not use it yet (Windows):   smoke.py

The reader, the numerical checks, plots, plain values, the time limits, the server (it solves, checks and serves the
page), the topic pages, and the examples of the guide. quick.py is the full test, and needs Maxima."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

TESTS = [('test_clock', ['test', 'test_integrator']), ('test_reader', ['test']), ('test_types', ['test']), ('test_printing', ['test']),
         ('test_phrases', ['test']), ('test_plot', ['test']), ('test_bare', ['test', 'test_values']),
         ('test_quad', ['test_known', 'test_divergent', 'test_rotated']), ('test_formulas', ['test_format', 'test_pages']),
         ('test_server', ['main']), ('test_help', ['main'])]


def main():
    import importlib
    for name, funcs in TESTS:
        m = importlib.import_module(name)
        for f in funcs:
            getattr(m, f)()
        print('passed', name, flush=True)
    print('all smoke tests passed')


if __name__ == '__main__':
    main()
