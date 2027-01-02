# Changes

## 0.2.0 (2027-01-02)

This release lets an AI assistant use the solver as a tool, and makes some slow problems quicker.

### New

- `solver/mcp_server.py` lets an AI assistant use the solver as a tool, over the Model Context Protocol, as the README
  describes. It opens no port: the assistant's program talks to it through stdin and stdout. It works on macOS, Linux
  and Windows, and the README gives examples of what to ask.

### Faster

- A Fourier transform is checked twice, not once, and takes about a fifth less time: the second check takes the real
  and imaginary parts of a complex integrand separately.
- An integral's second check keeps its numbers, so the later answers the solver waits for are not worked out again.
- Once there is a checked answer, a later one whose check is slow is dropped instead of waited for: one differential
  equation now takes 3 s instead of 24.

### Tests

- `tests/quick.py --jobs 4` runs four test files at a time: 12 minutes instead of 32 on a 10-core Mac.
- GitHub also tests the Dockerfile: it builds the image, solves a problem through the container's port, and runs the
  tests inside it.

### Requirements

Python 3.12 or newer, with SymPy, mpmath and python-flint, installed as the README says; with Docker, nothing else. The
tests run with Python 3.12 on macOS, Linux (Ubuntu) and Windows.

## 0.1.1 (2026-12-30)

This release makes the solver work on Windows, Linux and Docker as well as macOS, and makes it more reliable on slower
computers.

### Windows, Linux and Docker

- Windows: double-click `Start solver.bat` to start the solver. Maxima can be used on Windows too, and time limits work
  there without the timer signal Windows lacks.
- Linux: install steps are in the README.
- Docker: one image holds Ubuntu, Python, Maxima and the solver, so nothing else needs to be installed. Started as the
  README shows, it takes requests only from your own computer.
- The full tests now run on GitHub on Linux and Windows after every change, and on a Mac before each one.

### Slower computers

- The second check gets only the time the problem has left, so a slow computer still gets a checked answer rather than
  none.
- The second calculation over a region first tries each method briefly, then gives the full time to those that need
  it, so one slow method no longer uses up all the time.
- A check cut short by time is no longer remembered as finished, so a later try with more time does it again.
- Checking the answer to a differential equation first tries it without absolute values inside logarithms. This is much
  quicker, and worked steps no longer run out of time.
- The number check of an extremum on a curve or surface takes a third less time.

### Fixes

- When the solver was started from a terminal on macOS or Linux, Maxima's questions (such as "Is it an integer?")
  appeared in the terminal and were never answered, so Maxima gave no answer to those problems.
- Text files are read and written as UTF-8 everywhere, so Windows no longer falls back to its own encoding.
- When an integral is stopped, SymPy's integrator no longer refuses it afterwards.
- Maxima stops when the program that started it stops.
- Problems waiting for the solver are taken in the order they came in, even when two of them arrive at the same moment
  by the clock, as can happen on Windows.
- Topic pages are no longer marked as changed by Windows line endings.

### Requirements

Python 3.12 or newer, with SymPy, mpmath and python-flint, installed as the README says; with Docker, nothing else. The
tests run with Python 3.12 on macOS, Linux (Ubuntu) and Windows.

## 0.1.0 (2026-12-26)

The first release of Maths Workbench: a maths calculator that runs on your own computer, with topic pages on the methods behind it.

### What it solves

- Integrals: indefinite and definite, improper, with letters and conditions (`for a>0`); double, triple, line and
  surface integrals, and integrals over regions given by inequalities.
- Sums and series, limits, Taylor, Fourier and power series, and series in two variables.
- Laplace, Fourier, Fourier sine and cosine, and Mellin transforms, and their inverses.
- Differential equations and systems, with or without initial conditions.
- Equations, inequalities, matrix problems, vector calculus, extrema, and where a function increases or decreases.
- Plots, and plain values such as `cos(pi) + 5!` or `value(pi, 50)`.

### How it checks its answers

- Each answer is compared with numerical calculations, most of them twice by separate methods. The page says which:
  **Checked twice** or **Checked**. This is strong evidence, not a proof.
- An answer that holds only for some values of the letters says where it holds, and where it can, the solver also solves
  the rest of the range.
- When no answer can be checked, it says so, and gives a number where it can.
- Many answers come with worked steps.

### Topic pages

21 pages, on methods of integration, improper integrals, the Fourier and Laplace transforms, line and surface integrals,
the integral theorems, series, and differential equations. Each gives formulas with their conditions, examples that open
in the solver, and exercises that accept an answer in any equivalent form.

### How well it does

On its standard problem sets, written outside the solver (some of their misses were worked on, so these figures are not a blind test):

| set | solved |
|---|---|
| definite integrals | 47 of 50 |
| indefinite integrals | 50 of 50 |
| sums | 50 of 50 |
| transforms | 50 of 50 |
| mixed problems | 59 of 60 |
| a second mixed set | 60 of 60 |

No answer in these sets was wrong.

### Known limits

- Some integrals are not solved yet, among them ∫ arctan x/(x(1 + x²)) dx, ∫₀^{2π} e^{cos x} dx and
  ∫₀^{π/2} √(tan x) dx.
- Answers are checked numerically, not proved.
- Maxima is optional. Without it, some problems are not solved.

### Requirements

Python 3.12 or newer (3.12 and 3.14 are tested), with SymPy, mpmath and python-flint, installed as the README says. The
tests also need Node.js. It runs on macOS; other systems should work but have not been tried.
