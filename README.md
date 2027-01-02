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

Get the project: on its GitHub page choose **Code → Download ZIP** and unpack it, or `git clone` it. The solver needs
Python 3.12 or newer and three Python packages. The simplest way to get both is [uv](https://docs.astral.sh/uv/), which
also fetches the right Python for you. [Maxima](https://maxima.sourceforge.io) is optional: more problems are solved with it.

### macOS

In Terminal (with [Homebrew](https://brew.sh)):

    brew install uv
    brew install maxima          # optional
    cd path/to/the/project/solver
    uv venv --python 3.12
    uv pip install -r requirements.txt

To start it, double-click `Start solver.command` in the project folder; closing its window stops the solver. If you
downloaded the project as a ZIP file, macOS may refuse to open it the first time: right-click it, choose Open, and confirm.

### Windows

1. Install uv: open PowerShell and run `winget install astral-sh.uv`, then close PowerShell and open it again.
2. Optional: install Maxima, with the Windows installer from its site (keep the folder it suggests, `C:\maxima-…`) or
   with `choco install maxima`.
3. In PowerShell, go to the `solver` folder inside the project and set it up:

       cd path\to\the\project\solver
       uv venv --python 3.12
       uv pip install -r requirements.txt

To start it, double-click `Start solver.bat` in the project folder; closing its window stops the solver. Windows may
warn about a file from the internet: choose **More info**, then **Run anyway**.

### Linux

    curl -LsSf https://astral.sh/uv/install.sh | sh      # or your distribution's uv package
    sudo apt install maxima maxima-share                  # optional; or dnf, pacman, ...
    cd path/to/the/project/solver
    uv venv --python 3.12
    uv pip install -r requirements.txt

`maxima-share` holds Maxima's add-on library, which the solver uses for sums; some distributions install it with Maxima,
others do not. Or use [Docker](#docker), which needs nothing else installed.

To start it, run this from the project folder, and press Ctrl+C in that terminal to stop it:

    solver/.venv/bin/python solver/start.py

### Docker

On any system with Docker, from the project folder, build an image with Ubuntu, Python, Maxima and the solver (a few
minutes, once):

    docker build -t maths-workbench .

Then start the solver in it, and open http://127.0.0.1:8765 in your browser:

    docker run --rm -p 127.0.0.1:8765:8765 maths-workbench

Press Ctrl+C in that terminal to stop it. Keep `127.0.0.1:` in `-p`: it makes Docker take requests only from your own
computer. Without it, other computers on your network could use the solver too. Use port 8765 on both sides, since the
solver answers only pages that come from the address it serves.

After changing the files, build the image again.

### Without uv

With Python 3.12 or newer already installed (the tests run with 3.12), from the `solver` folder:

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt

On a Mac, `python3` is often an older version: check with `python3 --version`, and if it is older, use `python3.12`
or newer instead. On Windows, use `py -3.12 -m venv .venv` and `.venv\Scripts\pip install -r requirements.txt`.

## Use it

Start it as described for your system above, or on any system from the project folder with
`solver/.venv/bin/python solver/start.py` (on Windows: `solver\.venv\Scripts\python solver\start.py`). The full tests
run on Linux and Windows on GitHub after every change, and on a Mac before it. Windows and Linux have been used less than
macOS, though; please tell us how it goes.

The page opens in your browser. The server listens only on your own computer (127.0.0.1; in Docker, as long as `-p`
starts with `127.0.0.1:`), and the page sends nothing to the internet.
**How to use the solver**, on the page, lists every command with examples you can click to run.

Trying it for us? [TESTING.md](TESTING.md) says what to try and how to report a problem.

## Use it from an AI assistant

`solver/mcp_server.py` lets an AI assistant that supports the [Model Context Protocol](https://modelcontextprotocol.io)
use the solver as a tool, `solve`. The assistant sends it one problem, as you would type it on the page, and gets back
how it was read, the answer and its conditions, how well it was checked, and the steps. The assistant's program starts
the server itself and talks to it through stdin and stdout: no port is opened, and nothing else needs to be running.

Use full paths. On a Mac or Linux, with the project in `/path/to/maths-workbench` (put a path with spaces in quotes):

- **Claude Code:** `claude mcp add maths-workbench -- /path/to/maths-workbench/solver/.venv/bin/python /path/to/maths-workbench/solver/mcp_server.py`
- **Claude Desktop** and other assistants that take a JSON file: add

      "mcpServers": {
        "maths-workbench": {
          "command": "/path/to/maths-workbench/solver/.venv/bin/python",
          "args": ["/path/to/maths-workbench/solver/mcp_server.py"]
        }
      }

On Windows the program is `solver\.venv\Scripts\python.exe` (in JSON, write each `\` as `\\`).

Then ask in your own words. The assistant writes the problem for the solver and tells you how well the answer was
checked. Some examples, with roughly what it sends:

| Topic | You ask | The assistant sends |
|---|---|---|
| Integrals | What is the integral of x² e^(−x) from 0 to infinity? | `int(x^2*exp(-x), x, 0, oo)` |
| | Integrate 1/(a + b cos x) from 0 to 2π, for a > b > 0 | `int(1/(a+b*cos(x)), x, 0, 2*pi) for a>b, b>0` |
| | Integrate x² + y² over the unit disc | `int(x^2+y^2, [x,y], x^2+y^2<1)` |
| Series, limits | Does the sum of (−1)^k/√k converge? | `converges((-1)^k/sqrt(k), k, 1, oo)` |
| | Taylor series of tan x up to x⁷ | `taylor(tan(x), x, 0, 7)` |
| Transforms | Laplace transform of t² sin(ωt) | `laplace(t^2*sin(w*t), t, s)` |
| | Fourier transform of e^(−a x²) | `fourier(exp(-a*x^2), x, k)` |
| Differential equations | Solve y'' + y = 0 with y(0) = 1, y'(0) = 0 | `dsolve(y'' + y = 0, y(x), y(0)=1, y'(0)=0)` |
| Algebra | When is x² − 3x + 2 > 0? | `x^2-3*x+2>0` |
| Matrices | Eigenvectors of [[2, 1], [1, 2]] | `eigenvectors([[2,1],[1,2]])` |
| Vector calculus | Flux of (x³, y³, z³) out of the unit ball | `flux([x^3, y^3, z^3], x^2+y^2+z^2<1)` |

It is also useful to check your own work ("I got π/(2a) for the integral of 1/(x² + a²) from 0 to infinity: is that
right?"), to ask for the steps ("show the steps for the integral of x² sin x"), and to have an assistant hand each
integral or sum in a longer calculation to the solver instead of working it out itself. It sends one problem at a
time, and each takes up to about a minute.

The solver still works only on your computer, but **the problems and answers pass through the assistant**, which
usually runs in the cloud: don't use it for anything you would not send there. Pictures (`plot`, `field`, `contour`)
are not returned; open them on the page.

## Where things are

| Folder | What is in it |
|---|---|
| `topics/` | the topic pages as text; every formula on them is tested ([format](topics/README.md)) |
| `solver/gr/` | the reader, the engines, the numerical checks, the worked steps and the local server |
| `solver/tests/` | the tests and the problem sets ([how to run them](solver/tests/README.md)) |
| `web/` | the page: plain HTML and JavaScript, no build step |

## Licence

[MIT](LICENSE). [KaTeX](https://katex.org), in `web/vendor/`, has its own [MIT licence](web/vendor/KATEX-LICENSE.txt). SymPy, mpmath, python-flint
and Maxima are installed separately and have their own licences.
