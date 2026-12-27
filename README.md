<p align="center"><img src="web/logo.svg" width="112" height="112" alt="Maths Workbench logo"></p>

# Maths Workbench

An advanced maths calculator for university students and researchers that runs on your own computer. It solves integrals
(single, double, triple, line and surface integrals, and over regions given by inequalities), vector calculus, sums, integral
transforms, limits, series, equations and inequalities, differential equations and matrix problems, and it draws plots.
Plain values work too, such as `cos(pi) + 5!` or `value(pi, 50)`.

Each answer is compared with numerical calculations, most of them twice by separate methods, and the page says what was checked. That is strong
evidence, not a proof. Many answers come with worked steps. An answer that holds only for some values of the letters says
where it holds, and where it can the solver also solves the rest of the range: `int(sin(a*x)/x, x, 0, oo) for a real` gives
π sign(a)/2.

Topic pages explain the methods behind the solver: methods of integration, improper integrals, Fourier and Laplace transforms,
line and surface integrals, the integral theorems, series, and differential equations, 21 pages in all. Each gives the formulas
with their conditions, examples that open in the solver, and exercises that accept your answer in any equivalent form.

## Set it up

The simplest way is with [uv](https://docs.astral.sh/uv/), which also fetches the right Python for you (on a Mac with
Homebrew: `brew install uv`; on Windows: `winget install astral-sh.uv`). Then, from the project folder:

    cd solver
    uv venv --python 3.12
    uv pip install -r requirements.txt

Without uv you need Python 3.12 or newer already installed (3.12 and 3.14 are tested). On a Mac, `python3` is often an
older version: check with `python3 --version`, and if it is older, use `python3.12` or newer instead.

    cd solver
    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt

On Windows, use `py -3.12 -m venv .venv` and `.venv\Scripts\pip install -r requirements.txt`.

[Maxima](https://maxima.sourceforge.io) is optional; more problems are solved with it (on a Mac with Homebrew:
`brew install maxima`; on Windows, the installer from its site, or `choco install maxima`).

## Use it

On a Mac, double-click `Start solver.command`. If you downloaded the project as a ZIP file, macOS may refuse to open
it the first time: right-click it, choose Open, and confirm. On Windows, double-click `Start solver.bat`. Or run this from the project folder:

    solver/.venv/bin/python solver/start.py

(on Windows: `solver\.venv\Scripts\python solver\start.py`). Windows has not been tried yet; please tell us
how it goes.

The page opens in your browser. The server listens only on your own computer (127.0.0.1), and the page sends nothing to the internet.
**How to use the solver**, on the page, lists every command with examples you can click to run.

Trying it for us? [TESTING.md](TESTING.md) says what to try and how to report a problem.

## Test it

The tests also need Node.js.

    cd solver
    .venv/bin/python tests/quick.py

This takes about thirty minutes. It solves several hundred problems, compares the result with the last accepted one in
`tests/solved.json`, and checks that damaged answers are turned down.

## Where things are

| Folder | What is in it |
|---|---|
| `topics/` | the topic pages as text; every formula on them is tested ([format](topics/README.md)) |
| `solver/gr/` | the reader, the engines, the numerical checks, the worked steps and the local server |
| `solver/tests/` | the tests and the problem sets |
| `web/` | the page: plain HTML and JavaScript, no build step |

## Licence

[MIT](LICENSE). [KaTeX](https://katex.org), in `web/vendor/`, has its own [MIT licence](web/vendor/KATEX-LICENSE.txt). SymPy, mpmath, python-flint
and Maxima are installed separately and have their own licences.
