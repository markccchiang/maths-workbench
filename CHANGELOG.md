# Changes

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
