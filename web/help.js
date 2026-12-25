'use strict';
// The solver's user guide (#help). Plain page: it works without the solver running. Examples open in Solve and run.
const Help = (() => {
  const { E, tex } = GR;
  const ED = typeof EDITION !== 'undefined' ? EDITION : require('./edition.js');      // what this edition says about itself
  // ex('text') is an example that opens in Solve; c('text') is code that is only shown
  const ex = t => `<a class="hx" href="#solve/${encodeURIComponent(t)}" data-run>${E(t)}</a>`;
  const c = t => `<code>${E(t)}</code>`;
  const exs = (...a) => `<div class="hxs">${a.map(ex).join('')}</div>`;
  const rows = a => `<div class="tw"><table class="htab"><tbody>${a.map(r => `<tr>${r.map((x, i) => `<td>${i || x[0] === '<' ? x : c(x)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
  const fig = (name, cap) => `<figure class="archfig"><div class="archsc" tabindex="0" role="group" aria-label="Diagram, scrolls sideways on small screens">${Arch[name]()}</div><figcaption>${cap}</figcaption></figure>`;
  const mk = (k, t) => `<span class="mk ${k}">${t}</span>`;

  const PARTS = [
    ['start', 'Getting started', `
      <p>The solver runs on your own computer and sends nothing to the internet. On a Mac, double-click <b>Start solver.command</b> in the project folder; closing its window stops the solver. Or start it in Terminal, from the project folder:</p>
      <pre>solver/.venv/bin/python solver/start.py</pre>
      <p>It opens the <a href="#solve">Solver</a> page in your browser. If a solver is already running, that one is opened, or replaced if its code is out of date and you agree. The rest of the site, and this guide, work without it.</p>
      <ol>
        <li>Type a problem in the box, for example ${c('int(exp(-x^2), x, 0, oo)')}. As you type, the problem is shown below the box in ordinary notation, so you can see how it was read before you solve it.</li>
        <li>Press <kbd>Enter</kbd> or <b>Solve</b>. Most problems take a few seconds; hard ones can take up to about a minute. Press <b>Stop</b> to give up sooner. (<kbd>Shift</kbd>+<kbd>Enter</kbd> starts a new line.)</li>
        <li>Read the answer, how it was found, and how it was checked (see <a href="#help/answer">Reading an answer</a>).</li>
      </ol>
      <p>The buttons under the box insert common pieces such as ${c('int(…, x, 0, oo)')} or ${c('sqrt(…)')}; the text you had selected goes inside the brackets. <b>Clear</b>, the last one, empties the box; undo brings the text back. Click an example to solve it. Your last 20 problems are listed under <b>History</b>. The address in the browser holds the problem, so you can bookmark it or send it to yourself.</p>
      <p>Every example in this guide opens in Solve and runs when you click it.</p>`],

    ['typing', 'Writing maths', `
      <p>Type maths as on a calculator:</p>
      ${rows([
        ['+  -  *  /', 'add, subtract, multiply, divide'],
        ['x^2  or  x**2', 'powers; write ' + c('x^(1/3)') + ' with brackets for a fractional power'],
        ['2x  or  2*x', 'things written side by side are multiplied: ' + c('2x') + ', ' + c('ab') + ' and ' + c('2(x+1)') + ' all work, but the star is clearer'],
        ['n!   n!!', 'factorial, double factorial'],
        ['( )', 'brackets group; square brackets are also used for lists and matrices, so round ones are safest'],
        ['pi', 'the number π = 3.1415926535…; ' + c('Pi') + ', ' + c('PI') + ', ' + c('π') + ' and the <b>π pi</b> button mean the same. It is used exactly, so answers contain π and not a rounded decimal'],
        ['e   i   oo', 'the number e = 2.7182818284…, the imaginary unit, infinity (' + c('-oo') + ' for minus infinity)'],
        ['alpha  θ  λ', 'Greek letters, typed by name or as the letter itself'],
      ])}
      <p>Because ${c('e')}, ${c('E')}, ${c('i')} and ${c('I')} are numbers, do not use them as letters. A letter followed by a digit, such as ${c('x2')}, is one name (x₂).</p>
      <h3>Functions</h3>
      ${rows([
        ['sqrt  cbrt  exp  abs', 'square root, cube root, exponential, absolute value'],
        ['ln  log', 'both are the natural logarithm; ' + c('log10') + ' and ' + c('log2') + ' for other bases'],
        ['sin cos tan cot sec csc', 'trigonometric functions, in radians'],
        ['asin  or  arcsin, …', 'inverse trigonometric functions: asin, acos, atan, acot'],
        ['sinh cosh tanh coth', 'hyperbolic functions, and asinh, acosh, atanh'],
        ['gamma(x)  Gamma(a, x)', 'the gamma function; with two arguments, the upper incomplete gamma function'],
        ['beta(a, b)  psi(x)  zeta(s)', 'beta function, digamma function, Riemann zeta function'],
        ['H(n)  or  H_n', 'harmonic number 1 + 1/2 + … + 1/n, also ' + c('harmonic(n)') + '; ' + c('harmonic(n, m)') + ' adds up 1/jᵐ'],
        ['erf erfc erfi', 'error functions'],
        ['Ei Si Ci li', 'exponential, sine and cosine integrals, logarithmic integral'],
        ['J(n, x)  Y(n, x)', 'Bessel functions; ' + c('I(n, x)') + ' and ' + c('K(n, x)') + ' are the modified ones'],
        ['polylog(s, x)', 'polylogarithm, also ' + c('Li(s, x)')],
        ['binomial(n, k)', 'binomial coefficient'],
        ['rf(a, n)', 'rising factorial a(a + 1)…(a + n − 1), also ' + c('pochhammer(a, n)')],
        ['P(n, x)  H(n, x)  L(n, x)', 'Legendre, Hermite and Laguerre polynomials; ' + c('T(n, x)') + ' and ' + c('U(n, x)') + ' Chebyshev'],
        ['ellipk(k)  ellipe(k)', 'complete elliptic integrals, with the modulus k (not the parameter m = k²)'],
        ['hyp2f1(a, b, c, x)', 'Gauss hypergeometric function; also ' + c('hyp1f1(a, b, x)')],
        ['floor  sign  min  max', 'whole part, sign, smaller and larger of two values'],
        ['heaviside', 'the unit step: 1 for a positive argument, 0 for a negative one, as in ' + c('heaviside(t-2)*(t-2)^2')],
      ])}
      <p>${c('sin x')} and ${c('sin^2 x')} are understood, but brackets, as in ${c('sin(x)^2')}, avoid surprises: check how the problem is shown under the box.</p>
      <h3>LaTeX</h3>
      <p>Integrals and sums may also be typed, or pasted from a paper, in LaTeX:</p>
      ${exs('\\int_0^\\infty e^{-x^2}\\,dx', '\\sum_{n=1}^{\\infty} \\frac{1}{n^2}')}
      <h3>In words</h3>
      <p>Common problems may be asked in words. They are read by fixed rules, not by AI, and turned into the command, which is shown under the box:</p>
      ${exs('integral of x^3/(e^x-1) from 0 to infinity', 'antiderivative of x^2 sin x', 'laplace transform of t sin(at)', 'derivative of x^x', 'limit of sin(x)/x as x -> 0', 'sum of 1/n^2 from n=1 to infinity', "solve y''+2y'+5y=0 with y(0)=1 and y'(0)=-1", 'integral of sin(ax)/x from 0 to infinity, a real')}
      <p>Anything longer, or a word problem, is best typed as a command.</p>`],

    ['topics', 'Topic pages', `
      <p>The topic pages, listed at the top of the contents, explain one subject each: the formulas with their conditions, the idea behind them, solved examples, common mistakes and exercises. They work without the solver; only <b>Try it</b> and the commands need it.</p>
      <ul>
        <li><b>LaTeX</b> copies a formula, <b>Try it</b> solves an example of it.</li>
        <li>In an exercise, type your answer and press <b>Check</b>. It is compared by numbers, so any correct form is accepted. Where the answer is a number, three or four correct digits are enough.</li>
        <li><b>Another problem like this</b> changes the numbers. There are five of each kind.</li>
        <li>Every formula was tested with numbers when the page was made. That is strong evidence, not a proof.</li>
      </ul>`],
    ['letters', 'Letters and conditions', `
      <p>Letters other than the variable stand for numbers you have not fixed, such as ${c('a')} in ${c('int(exp(-a*x), x, 0, oo)')}. Unless you say otherwise, <b>they are taken as positive real numbers</b>. The page shows this under the problem as <i>Assumed</i>.</p>
      <p>To say something else, add ${c('for')} and the conditions at the end, separated by commas or ${c('and')}:</p>
      ${exs('int(1/(a+b*cos(x)), x, 0, 2*pi) for a>b, b>0', 'int(x^(s-1)/(1+x), x, 0, oo) for 0<s<1', 'int(x^n*exp(-x), x, 0, oo) for n integer, n>0')}
      <p>You can write ${c('<  >  <=  >=  !=')}, chains like ${c('0<s<1')}, and ${c('n integer')}. The conditions under which the answer holds are shown with it, under <i>Holds when</i>.</p>
      <p>Two cases are different: the unknowns of an equation in ${c('solve')} may be any complex number, and in a plot every letter other than the variable needs a value (${c('for a=2')}).</p>`],

    ['kinds', 'Kinds of problems', `
      <h3>Definite integrals</h3>
      <p>${c('int(f, x, from, to)')}. Limits may be ${c('oo')} or ${c('-oo')}.</p>
      ${exs('int(x^3/(exp(x)-1), x, 0, oo)', 'int(1/(x^2+a^2), x, -oo, oo)', 'int(sin(x)/x, x, 0, oo)')}
      <p>If no formula is found, the numerical value is still given when it can be computed (marked <i>Number only</i>), and when the integral has no finite value the page says so.</p>

      <h3>Double and triple integrals</h3>
      <p>Put one integral inside another, with both limits for each variable: ${c('int(int(f, y, from, to), x, from, to)')}. The limits of an inner variable may contain the outer ones. The short form ${c('int(f, (y, 0, x), (x, 0, 1))')} lists the inner variable first, and LaTeX works too.</p>
      ${exs('int(int(x*y, y, 0, x), x, 0, 1)', 'int(int(exp(y^2), y, x, 1), x, 0, 1)', 'int(int(exp(-x^2-y^2), y, -oo, oo), x, -oo, oo)', 'int(int(abs(x-y), y, 0, 1), x, 0, 1)', 'int(int(int(1, z, 0, 1-x-y), y, 0, 1-x), x, 0, 1)', '\\int_0^1\\int_{x^2}^{x} 6xy\\,dy\\,dx')}
      <ul>
        <li>The solver integrates from the inside out, changes the order of integration, uses polar coordinates for discs, sectors and the whole plane, or cuts the region where an expression inside |…| changes sign. The worked steps show which.</li>
        <li>If you have already changed to polar coordinates yourself, remember the extra factor r: ${c('int(int(r^2*r, r, 0, 1), t, 0, 2*pi)')}.</li>
        <li>For a few integrals the order changes the value. The answer is for the order you typed, and a note says so.</li>
      </ul>
      <p>A <b>region given by inequalities</b> needs no limits: type the function and then the inequalities, ${c('int(f, inequality, inequality, …)')}. The variables are the letters x, y and z that you use; to choose them, put them in square brackets first, ${c('int(f, [u,v], inequality, …)')}. Use 1 for f to get an area or a volume.</p>
      ${exs('int(x*y, x>0, y>0, x+y<1)', 'int(exp(-x^2-y^2), [x,y], x^2+y^2<a^2)', 'int(1, [x,y], x^2+y^2<1, (x-1)^2+y^2<1)', 'int(1, [x,y,z], sqrt(x^2+y^2)<z<1)', '\\iint_{x^2+y^2\\le 1} (x^2+y^2)\\,dx\\,dy')}
      <ul>
        <li>The solver works out the limits itself, or uses polar, cylindrical or spherical coordinates. The limits are compared with the inequalities at sample points. With two variables and no other letters, a picture of the region comes with the answer.</li>
        <li>If the shape depends on the letters, say how, as in ${c('int(1, [x,y], x^2+y^2<a^2, x>b) for a>b')}.</li>
        <li>If no point meets all the inequalities, the integral is 0 and the page says so. If the value depends on how the region is cut up, the page says that it has no value of its own.</li>
      </ul>

      <h3>Values</h3>
      <p>An expression with no letters is worked out: the exact value where there is one, and 20 digits. Type it as it is, or as ${c('value(...)')}. Numbers, ${c('pi')}, ${c('e')}, ${c('i')}, ${c('5!')} and every function in the list below may be used. Letters may be given values, with ${c('for x=3')} after the expression or inside: ${c('value(x^2, x=3)')}. For more digits, up to 1000, add the number: ${c('value(pi, 50)')}. The check works out the expression as typed with mpmath, apart from SymPy, and compares it with the answer.</p>
      ${exs('cos(pi) + sin(pi/2)', '5!', '10!/(3!*7!)', 'sqrt(8)', 'gamma(1/2)', 'exp(i*pi)', 'zeta(3)', 'x^2 + 1 for x=3', 'value(sin(x)/x, x=1/2)', 'value(pi, 50)')}

      <h3>Indefinite integrals</h3>
      <p>${c('int(f, x)')}: an antiderivative, shown with + C.</p>
      ${exs('int(x^2*sqrt(a^2-x^2), x)', 'int(1/(1+x^3), x)')}

      <h3>Sums and series</h3>
      <p>${c('sum(f, k, from, to)')}. The upper limit may be ${c('oo')} or a letter, giving a closed form.</p>
      ${exs('sum(1/k^4, k, 1, oo)', 'sum(x^k/k!, k, 0, oo)', 'sum(k^3, k, 1, n)', 'sum(H(k)/k^2, k, 1, oo)', 'sum(cos(k*x)/k^2, k, 1, oo) for 0<x<2*pi')}

      <h3>Integral transforms</h3>
      <p>The function, its variable, and the variable of the result. Definitions differ between sources, so the answer repeats the one used:</p>
      ${rows([
        ['laplace(f, t, s)', tex('\\int_0^\\infty f(t)\\,e^{-st}\\,dt')],
        ['ilaplace(F, s, t)', 'the inverse Laplace transform'],
        ['fourier(f, x, k)', tex('\\frac{1}{\\sqrt{2\\pi}}\\int_{-\\infty}^{\\infty} f(x)\\,e^{ikx}\\,dx')],
        ['fouriersin(f, x, k)', tex('\\sqrt{2/\\pi}\\int_0^\\infty f(x)\\sin(kx)\\,dx') + '; ' + c('fouriercos') + ' likewise with cos'],
        ['mellin(f, x, s)', tex('\\int_0^\\infty f(x)\\,x^{s-1}\\,dx')],
      ])}
      <p>A Fourier transform holds for every real ${c('k')}, written with ${tex('|k|')} or ${tex('\\operatorname{sign} k')} where the two sides differ; type ${c('for k>0')} to have one side only. The other transforms are for ${c('s > 0')} or ${c('k > 0')} unless you say otherwise. A periodic function with jumps or corners, such as ${c('abs(sin(t))')} or ${c('t - floor(t)')}, is transformed over one period; an inverse with a logarithm or an inverse tangent is found from its derivative.</p>
      ${exs('laplace(t^2*sin(w*t), t, s)', 'ilaplace(1/(s^2+2*s+5), s, t)', 'ilaplace(exp(-2*s)/(s^2+1), s, t)', 'laplace(heaviside(sin(pi*t)), t, s)', 'ilaplace(ln((s+2)/(s+1)), s, t)', 'fourier(exp(-a*x^2), x, k)', 'fourier(x/(x^2+1), x, k)', 'mellin(exp(-x), x, s)')}

      <h3>Derivatives, limits and Taylor series</h3>
      ${rows([
        ['diff(f, x)', 'the derivative; ' + c('diff(f, x, n)') + ' the n-th, up to 12'],
        ['diff(f, x, n, p)', 'the n-th derivative at x = p; also ' + c('diff(f, x, n) for x = p')],
        ['diff([x(t), y(t)], t, n)', 'dⁿy/dxⁿ of a curve given by a parameter, in t (n up to 6); a fourth argument gives its value at t = t₀. For dⁿx/dyⁿ swap the two'],
        ['diff(F = G, x, n)', 'y⁽ⁿ⁾ where y = y(x) is given by the equation; differentiate by y for x = x(y). A point ' + c('[x0, y0]') + ' of the curve as the fourth argument gives the value there. The answer may use the equation to be shorter'],
        ['diff(f, x, n)  with the letter n', 'the n-th derivative for every n, from the rules for (ax + b)ᵖ, eᵃˣ, cˣ, sin, cos and ln, partial fractions, products of sines and cosines as sums, eᵃˣ sin bx, and Leibniz\'s rule for a polynomial times one of these'],
        ['diff(f, x, y)', 'a mixed partial derivative: by x, then by y; more letters for higher ones, as in ' + c('diff(f, x, y, y)') + '. Add ' + c('for x = 1, y = 2') + ' for its value at a point'],
        ['diff(f, [x, y], n)', 'the total differential: ' + c('diff(f, [x, y])') + ' gives df = (∂f/∂x) dx + (∂f/∂y) dy, and with n (up to 4) dⁿf, written in dx, dy, dz. A point ' + c('[x0, y0]') + ' as the fourth argument, or ' + c('for x = x0, y = y0') + ', gives it there'],
        ['limit(f, x, a)', 'the limit as x → a; add ' + c('+') + ' or ' + c('-') + ' for one side: ' + c('limit(f, x, 0, +)')],
        ['taylor(f, x, a, n)', 'the Taylor series about a, up to the power n (at most 20)'],
      ])}
      ${exs('diff(x^x, x)', 'diff(x^5, x, 3)', 'diff(x*log(x), x, 2, 2)', 'diff([t^2, t^3], t, 2)', 'diff(x^2 + y^2 = r^2, x, 2)', 'diff(x*y = 1, x, 2, [2, 1/2])', 'diff(1/(x^2 - 1), x, n)', 'diff(x^2*exp(3*x), x, n)', 'diff(x^2*sin(y), x, y, y)', 'diff(x*exp(y), x, y) for x = 1, y = 0', 'diff(x^2*y + y^3, [x, y])', 'diff(sin(x)*cos(y), [x, y], 2)', 'diff(x*y*z, [x, y, z], 1, [1, 2, 3])', 'limit((1+a/x)^x, x, oo)', 'limit(1/x, x, 0, +)', 'taylor(tan(x), x, 0, 7)', 'taylor(ln(x), x, 1, 4)')}

      <h3>Convergence and Fourier series</h3>
      ${rows([
        ['converges(a, k, 1, oo)', 'whether the infinite sum of a converges absolutely, converges conditionally or diverges, and which test shows it; complex terms too, with ' + c('i') + ' for the imaginary unit'],
        ['powerseries(f, x, a)', 'the whole Taylor series of f about a, with its general term, and every x for which it equals f; built from the series of e^x, sin, cos, sinh, cosh, ln(1 + x) and (1 + x)^p, with steps. For an integral up to x type ' + c('integrate(h, t, 0, x)')],
        ['fouriervalue(f, x, a, b, p)', 'the sum of the Fourier series of f on (a, b) at x = p, by Dirichlet\'s theorem: the mean of the limits of f from the left and from the right (at an end, from the other end too)'],
        ['powerseries(f, x, a, y, b)', 'the whole series of f(x, y) in powers of x − a and y − b, and where it converges: the terms of each degree from the series of f along lines through (a, b), with steps'],
        ['taylor(f, x, a, y, b, n)', 'the terms of f(x, y) up to degree n'],
        ['approx(f, x, a, x0, eps)', 'the fewest terms of the Taylor series of f about a whose sum at x0 is within eps of f(x0), with their sum and a bound for the error, from the ratio of each term to the one before; f may be ' + c('integrate(h, t, 0, x)') + ', also with h like ' + c('sin(t)/sqrt(t)')],
        ['approxerror(f, x, a, x0, N)', 'the sum of the first N terms at x0, and a bound for the error'],
        ['approxwhere(f, x, a, N, eps)', 'the x for which the first N terms are within eps of f'],
        ['converges(a, k, 0, oo, x)', 'every x for which a series in x converges: for a power series the radius of convergence too, both ends included, without an x where one of the first terms has no value; also series in 1/x or e^(-x), x in a power such as 1/k^x, x inside sin or cos, and sums of two such series'],
        ['fourierseries(f, x, a, b)', 'the Fourier series of f on (a, b), repeated with the period b − a: the mean, aₙ and bₙ. Use ' + c('abs') + ', ' + c('sign') + ', ' + c('max') + ' and ' + c('min') + ' for corners and jumps'],
      ])}
      ${exs('converges((-1)^k/sqrt(k), k, 1, oo)', 'converges(k!/k^k, k, 1, oo)', 'converges(i^k/k, k, 1, oo)', 'converges(rf(1/2, k)/k!, k, 1, oo)', 'converges((x-1)^k/(k*3^k), k, 1, oo, x)', 'converges(1/(k*x^k), k, 1, oo, x)', 'powerseries(log(x), x, 1)', 'approx(cos(x), x, 0, pi/8, 0.0001)', 'approxwhere(sin(x), x, 0, 2, 0.0001)', 'powerseries(1/(1-x-y), x, 0, y, 0)', 'taylor(exp(x)*sin(y), x, 0, y, 0, 3)', 'fourierseries(x, x, -pi, pi)', 'fourierseries(abs(x), x, -L, L)', 'fouriervalue(x, x, 0, 2*pi, 0)')}

      <h3>Simplify, factor, expand</h3>
      ${exs('simplify(sin(x)^2+cos(x)^2)', 'factor(x^4+4)', 'expand((a+b)^4)')}

      <h3>Equations</h3>
      <p>Type the equation as it is, or use ${c('solve(equation, x)')} to say which letter is the unknown. Without the command, the unknown is the only letter, or x if there are several. Inside ${c('solve')}, an expression without ${c('=')} is set equal to 0. For several equations, list both the equations and the unknowns in square brackets (up to six).</p>
      ${exs('x^2=4', '\\frac{2x+1}{x-3}=1', 'x+y=10, x-y=2', 'solve(x^2-5*x+6=0, x)', 'solve(x^4=16, x)', 'solve([x+y=10, x-y=2], [x, y])', 'solve([x+y+z=6, x-y=1, y-z=1], [x, y, z])')}
      ${exs('solve(sin(x)=1/2, x)', 'solve(exp(x)=3*x, x)', 'solve(sin(x)=x/2, x)')}
      <ul>
        <li><b>Polynomial equations</b>: all solutions are given, complex ones included, and the solver confirms that none is missing.</li>
        <li><b>Other equations in one unknown</b>: the real solutions are given. The solver searches for them with numbers, closely between −50 and 50 and more coarsely beyond, and refuses a list that leaves one out.</li>
        <li><b>Trigonometric equations</b> repeat, so their solutions hold a letter for any whole number: x = π/6 + 2πn with n = 0, ±1, ±2, …</li>
        <li><b>No formula</b>: the solutions are given as decimals, with ≈, as for sin x = x/2.</li>
        <li>Solutions without end are written with a whole number n, and the answer says which n count: cos(1/x) = 0 has x = 1/(π/2 + πn). Where there is no formula, as for tan x = x, the solutions closest to 0 are listed, and the answer says that there are more. For sin(1/x) = x they crowd towards 0, so those furthest from 0 are listed.</li>
        <li><b>Several equations</b>: the check cannot always show that the list is complete. The answer then says so.</li>
        <li>A value at which the equation as you typed it divides by zero is not a solution, even when the factor cancels.</li>
      </ul>

      <h3>Inequalities</h3>
      <p>Type the inequality as it is, or use ${c('solve(inequality, x)')}, with ${c('<')}, ${c('>')}, ${c('<=')} or ${c('>=')}. Both ends may be typed at once, as in ${c('1<x^2<=4')}, and several inequalities that must all hold go in square brackets.</p>
      ${exs('x^2-3*x+2>0', 'solve(x^2-3*x+2>0, x)', 'solve((2*x+1)/(x-3)<=1, x)', 'solve(abs(x-3)<2, x)', 'solve(sin(x)>1/2, x)', 'solve([x^2<9, x>1], x)', 'x*sin(x)>0', 'solve(a*x^2+b*x+c>0, x)')}
      <ul>
        <li>The unknown is a real number. Where a side has no real value, the inequality does not hold.</li>
        <li>With two unknowns, x and y, the answer is a shaded region: see <a href="#help/plots">Plots</a>. To solve for one of them instead, name it, as in ${c('solve(x+y<4, x)')}.</li>
        <li>For inequalities that repeat, like sin x &gt; 1/2, the answer gives one stretch with 2πn added, for any whole number n.</li>
        <li>When the answer depends on the letters, one case is shown with its condition, and the others are buttons under <b>Other cases</b>.</li>
        <li>For a product such as x sin x &gt; 0 the answer is given apart for x &lt; 0 and x &gt; 0. Other inequalities with endless solutions that do not repeat, such as x cos x &gt; 1, are not handled. x^x is taken for x &gt; 0 only.</li>
      </ul>
      <p>${c('domain(f, x)')} gives the <b>domain</b> of f: every real x where f has a real value. Each part of f must have one: a square root needs what is under it to be ≥ 0, a logarithm needs more than 0, a fraction a divisor that is not 0, arcsin and arccos a number from −1 to 1. The variable may be left out when f has only one letter.</p>
      ${exs('domain(sqrt(3-x), x)', 'domain(1/(x^2-9), x)', 'domain(log((x-1)/(x+3)), x)', 'domain(sqrt(x-1)+1/sqrt(4-x), x)', 'domain(asin(x/3-1), x)', 'domain(tan(2*x))', 'domain(sqrt(a^2-x^2), x) for a>0')}
      <ul>
        <li>The steps list what each part needs, solve each as an inequality, and put them together.</li>
        <li>The domain is that of f as typed: ${c('x^2/x')} has no value at x = 0, and x·√(x² − 2) none at x = 0, since √(−2) is not real.</li>
      </ul>
      <p>For a function of two or three variables, list them: ${c('domain(f, [x, y])')} or ${c('domain(f, [x, y, z])')}, or just ${c('domain(f)')} when the letters are x, y and z. The answer is the conditions that must all hold, written plainly: one in a single variable is solved, as −1 ≤ y ≤ 1, and one in x² + y² alone is solved for x² + y². In the plane the domain is also drawn, shaded.</p>
      ${exs('domain(sqrt(4-x^2-y^2))', 'domain(log(x-y), [x, y])', 'domain(sqrt(9-x^2)+asin(y/2))', 'domain(1/sqrt(x-y^2))', 'domain(sqrt((x^2+y^2-1)*(4-x^2-y^2)))', 'domain(log(x*y*z))', 'domain(sqrt(x^2+y^2-a^2), [x, y]) for a>0')}

      <h3>Differential equations</h3>
      <p>${c('dsolve(equation, y(x), conditions…)')}, or just the equation and its conditions, as in ${c("y''+y=0, y(0)=1, y'(0)=0")}: the letter with primes is the function, of x, or of t if t appears instead or the function is called x. Write derivatives as ${c("y'")}, ${c("y''")}, ${c("y'''")} or ${c('diff(y, x, 2)')}. The unknown function and its variable can be any letters, as in ${c('u(t)')}. Equations up to order 6.</p>
      ${exs("dsolve(y'' + y = 0, y(x))", "dsolve(y' = x*y, y(x), y(0)=1)", "dsolve(y''+2*y'+5*y=0, y(x), y(0)=1, y'(0)=0)", "dsolve(y'' + y = 0, y(x), y(0)=0, y(pi/2)=1)", "dsolve(u' = -u/tau, u(t), u(0)=V)")}
      <ul>
        <li>Without conditions you get the general solution, with arbitrary constants C1, C2, …: one for each order.</li>
        <li>Starting values give the function and its derivatives at one point, up to one less than the order: ${c("y(0)=1, y'(0)=0")}.</li>
        <li>Boundary values give the function at two points: ${c('y(0)=0, y(pi/2)=1')}. Sometimes no solution meets them, or infinitely many do; the answer then says so.</li>
        <li>When the equation has several solutions (for example a square root), each is listed. Solutions that the usual method loses by dividing, such as y = 0, are named below the answer.</li>
        <li>Only answers of the form y = … are given. Partial differential equations, and answers that can only be written implicitly, are not handled.</li>
        <li>To choose the range of the plot, add it at the end: ${c('for 0<x<20')}.</li>
      </ul>
      <p>A <b>system</b> goes in square brackets, with its functions in the order you want them: ${c('dsolve([equation, equation], [x(t), y(t)], conditions…)')}. You can also write it with a matrix.</p>
      ${exs("dsolve([x' = 2*x + y, y' = x + 2*y], [x(t), y(t)], x(0)=1, y(0)=0)", "dsolve([x' = y, y' = -x + sin(t)], [x(t), y(t)])", "dsolve([x'' = -2*x + y, y'' = x - 2*y], [x(t), y(t)], x(0)=1, x'(0)=0, y(0)=0, y'(0)=0)", "dsolve(X' = [[4,1],[-2,1]]*X, X(t), X(0)=[1,0])")}
      <ul>
        <li>Linear systems with constant coefficients are solved by eigenvalues, with or without a right-hand side, as long as the eigenvalues have a simple form. For three or more functions they often do not.</li>
        <li>Other systems are solved when one equation holds a single function, so that they can be solved one after the other, or when every coefficient has the same factor, as in ${c("x' = t*y, y' = t*x")}.</li>
        <li>In the matrix form the functions are called x, y and z (or u, v, w, x, … for more than three).</li>
        <li>Up to 6 functions, with orders that add up to 6 at most.</li>
      </ul>
      <p><b>When there is no formula</b>, the solution is calculated from its starting values and shown as a plot and a table, marked <i>Numerical solution</i>. This works for single equations and for systems.</p>
      ${exs("dsolve([x' = x*(1-y), y' = y*(x-1)], [x(t), y(t)], x(0)=2, y(0)=1)", "dsolve(y'' = -sin(y), y(x), y(0)=1, y'(0)=0) for 0<x<20", "dsolve(y' = x^2+y^2, y(x), y(0)=1)")}
      <ul>
        <li>Every starting value must be given, all at the same point, and every letter needs a number: ${c('for a=2, b=1')}.</li>
        <li>The start may be a point where the equation divides by zero, as in ${c("x*y''+2*y'+x*y^5=0")} at x = 0, if a power series starts there and the values fix it.</li>
        <li>The range is 10 from the starting point unless you give one.</li>
        <li>Two different methods do the calculation, and only the part where they agree is shown. If the solution reaches infinity, the answer says where.</li>
      </ul>

      <h3>Euler and Runge–Kutta, step by step</h3>
      <p>These two commands show a method as it is taught: every step in a table, the first ones in full, the error against an accurate solution, and what shorter steps change. Give the equation, its starting values, the length of a step and the number of steps.</p>
      ${rows([
        ["euler(y' = f, y(x), y(0)=1, h, n)", 'Euler’s method'],
        ["rk4(y' = f, y(x), y(0)=1, h, n)", 'the Runge–Kutta method of order 4'],
      ])}
      ${exs("euler(y' = x - y, y(x), y(0)=1, 1/10, 10)", "rk4(y'' = -sin(y), y(x), y(0)=1, y'(0)=0, 1/4, 8)", "euler([x' = y, y' = -x], [x(t), y(t)], x(0)=1, y(0)=0, 1/5, 10)")}
      <p>The result is the method’s, not the solution. For a good numerical solution use ${c('dsolve')}.</p>

      <h3>Direction fields and phase portraits</h3>
      <p>${c("field(y' = f)")} draws the slope at each place and solutions through it. For two equations without t, or one with y″, it draws the <b>phase portrait</b>: orbits with their direction, and the equilibria with their kinds. Below it stands how the kinds follow from the eigenvalues.</p>
      ${exs("field(y' = x - y)", "field(y' = x - y, y(0)=1, y(0)=-1)", "field([x' = x*(1-y/2), y' = y*(x/4-1/2)], [x,0,6], [y,0,5])", "field(y'' = -sin(y)-y'/5)")}
      <p>Points in brackets, such as ${c('[0,1]')}, choose the solutions to draw; ${c('[x,-3,3]')} chooses the part to show.</p>

      <h3>Matrices</h3>
      <p>Write a matrix as a list of rows: ${c('[[1,2],[3,4]]')}. Entries may be numbers, fractions or expressions with letters; up to 8 by 8.</p>
      ${rows([
        ['det(A)', 'determinant'],
        ['inverse(A)', 'inverse; ' + c('A^(-1)') + ' also works'],
        ['transpose(A)  trace(A)', 'transpose, trace'],
        ['rank(A)  rref(A)', 'rank, reduced row echelon form'],
        ['nullspace(A)', 'a basis of the null space (the vectors v with A·v = 0)'],
        ['eigenvalues(A)', 'eigenvalues, each with how often it occurs'],
        ['eigenvectors(A)', 'each eigenvalue with a basis of its eigenvectors'],
        ['charpoly(A, t)', 'characteristic polynomial det(t·I − A), in the letter you choose'],
        ['A + B,  A - B,  2*A,  A*B,  A^5', 'arithmetic; ' + c('*') + ' between matrices is the matrix product'],
      ])}
      ${exs('det([[a,b],[c,d]])', 'inverse([[a,1],[1,a]]) for a>1', 'eigenvectors([[2,1],[1,2]])', 'nullspace([[1,2],[2,4]])', 'rref([[1,2,3],[4,5,6]])', 'charpoly([[1,2],[3,4]], t)', '[[1,1],[0,1]]^5', '[[1,2],[3,4]]*[[5],[6]]')}

      <h3>Vector calculus</h3>
      <p>Write a vector field by its components in square brackets. The variables are x, y and z unless you name them, as in ${c('grad(u^2*v, [u,v])')}.</p>
      ${rows([
        ['grad(f)  laplacian(f)  hessian(f)', 'gradient, Laplacian and the matrix of second derivatives of a function'],
        ['grad(f, [x,y], [x0,y0])', 'the gradient at a point; also ' + c('grad(f, [x,y]) for x = x0, y = y0')],
        ['div([P,Q,R])  curl([P,Q,R])', 'divergence and curl of a field; in the plane the curl is one function'],
        ['curl([P,Q,R], cylindrical)', 'grad, div, curl and laplacian in polar, cylindrical or spherical coordinates; the components are along the unit vectors. Cylindrical: r, phi, z. Spherical: r, theta (from the z axis), phi. Other names go in front: ' + c('div([u^2,0,0], [u,v,w], spherical)')],
        ['jacobian([f,g], [r,t])', 'the matrix of first derivatives'],
        ['directional(f, [x,y], [1,1], [2,0])', 'derivative in the direction [1,1] at the point [2,0]; without the point, everywhere'],
        ['potential([P,Q])', 'a function with this gradient, or a proof that there is none'],
        ['lineint(F, [x(t),y(t)], t, a, b)', 'line integral: F·dr for a field, f ds for a function (1 gives the length)'],
        ['surfint(F, z=g(x,y), region)', 'surface integral over a graph: the flux for a field, f dS for a function (1 gives the area)'],
        ['surfint(F, [x,y,z], (u,a,b), (v,c,d))', 'the same over a surface with two parameters'],
        ['flux(F, region)', 'flux out through the edge of a region, by the theorem of Gauss or Green'],
        ['circulation([P,Q], region)', "integral once around the edge, counterclockwise, by Green's theorem"],
      ])}
      ${exs('grad(x^2*y+y^3)', 'grad(x^2+y^2-x*y, [x,y], [1,3])', 'curl([x*y, y*z, z*x])', 'curl([0, r, 0], cylindrical)', 'laplacian(1/r, spherical)', 'directional(x^2+y^2, [x,y], [3,4], [1,2])', 'potential([2*x*y, x^2])', 'lineint([-y, x], [cos(t), sin(t)], t, 0, 2*pi)', 'surfint(1, z=x^2+y^2, x^2+y^2<1)', 'flux([x^3, y^3, z^3], x^2+y^2+z^2<1)', 'circulation([-y^3, x^3], x^2+y^2<1)', '\\nabla\\cdot(x^2, y^2, z^2)')}
      <ul>
        <li>If the field has no value at a point inside, as 1/r² at the origin, the theorems do not apply. For a disc or a ball the solver then integrates over the edge itself and says so. For other regions, type the line or surface integral.</li>
        <li>The flux through a surface has a sign. Below the answer the page names the side it is counted towards.</li>
        <li>With two variables and no other letters, a picture comes with the answer: the field as arrows, contour lines, the region or path, and the direction in which it is followed.</li>
        <li>In LaTeX, \\nabla f, \\nabla\\cdot F, \\nabla\\times F and \\nabla^2 f are read, for x, y and z. Other coordinates need the commands, as in ${c('div([r^2,0,0], spherical)')}. Many books swap the names of the two angles of spherical coordinates; here theta is measured from the z axis.</li>
      </ul>

      <h3>Curves</h3>
      <p>A curve is a list of components in its parameter, ${c('[cos(t), sin(t), t]')}; a function ${c('f')} with its variable for the graph y = f(x); or an equation in x and y. A number after it, or a point for an equation, asks for the value there.</p>
      ${rows([
        ['curvature([x(t),y(t),z(t)], t)', 'curvature κ = |r′ × r″| / |r′|³; also ' + c('curvature(f, x, a)') + ' for a graph and ' + c('curvature(F = G, [a, b])') + ' for a curve given by an equation'],
        ['curvatureradius(f, x)', 'radius of curvature R = 1/κ'],
        ['torsion([x(t),y(t),z(t)], t)', 'torsion τ = (r′ × r″) · r‴ / |r′ × r″|² of a curve in space'],
        ['tangent(r, t)  normal(r, t)  binormal(r, t)', 'unit tangent T, principal normal N (towards the inside of the bend) and binormal B = T × N'],
        ['frenet(r, t, a)', 'T, N and B together (T and N for a plane curve)'],
        ['arclength([x(t),y(t)], t, a, b)', 'length of the arc; ' + c('arclength(f, x, a, b)') + ' for a graph'],
      ])}
      ${exs('curvature([cos(t), sin(t), t], t)', 'curvature(x^4-4*x^3-18*x^2, x, 0)', 'curvature(x^2/a^2 + y^2/b^2 = 1, [a, 0])', 'curvatureradius(x^3, x)', 'torsion([t, t^2, t^3], t)', 'frenet([1-cos(t), sin(t), t], t, pi/2)', 'normal([t, t^2], t)', 'arclength(cosh(x), x, 0, 1)', 'arclength([t^2, t^3], t, 0, 1)')}
      <ul>
        <li>The check does not use the formulas: the derivatives of the curve come from its values as difference quotients, and a curve given by an equation is followed numerically.</li>
      </ul>

      <h3>Tangent lines, planes and circles</h3>
      <p>The curve is typed as above, followed by the point: the parameter's value, x for a graph, or the point itself, ${c('[2, 4, 8]')}. A curve where two surfaces meet is ${c('[F = G, H = K]')}, and a surface is an equation in x, y and z.</p>
      ${rows([
        ['tangentline(curve, t, a)  normalline(…)', 'the tangent and the normal line; in space, ' + c('normalline') + ' is the principal normal, and a line is (x − x₀)/a = (y − y₀)/b = (z − z₀)/c'],
        ['binormalline(…)', 'the binormal line of a curve in space'],
        ['normalplane(…)  osculatingplane(…)  rectifyingplane(…)', 'the planes of the moving trihedron: at right angles to T, to B and to N'],
        ['tangentplane(F = G, [a, b, c])', 'the tangent plane of a surface; ' + c('normalline(F = G, [a, b, c])') + ' its normal line'],
        ['curvaturecentre(f, x, a)', 'the centre of curvature'],
        ['osculatingcircle(f, x, a)', 'the circle of curvature (x − X)² + (y − Y)² = R²'],
        ['evolute([x(t), y(t)], t)', 'the curve of the centres of curvature; ' + c('evolute(F = G)') + ' gives an equation, for a polynomial F'],
      ])}
      ${exs('tangentline(x^3, x, 1)', 'normalline(x^3+y^2+2*x-6=0, [-1, 3])', 'tangentline([t, t^2, t^3], t, [2, 4, 8])', 'osculatingplane([t, t^2, t^3], t, 2)', 'tangentline([x^2+y^2+z^2=25, x+z=5], [2, 2*sqrt(3), 3])', 'tangentplane(z = x^2 + y^2, [1, -2, 5])', 'curvaturecentre(x*y=1, [1, 1])', 'osculatingcircle(exp(x), x, 0)', 'evolute([a*cos(t), b*sin(t)], t)', 'evolute(y^2 = 2*p*x)')}
      <ul>
        <li>An equation stays right when it is multiplied by a number, so the check compares the line, plane or circle itself with the one found from the curve's derivatives, calculated as difference quotients.</li>
        <li>In words: <i>tangent to y = x^3 at x = 1</i>, <i>tangent plane to z = x^2 + y^2 at (1, -2, 5)</i>, <i>osculating plane of x = t, y = t^2, z = t^3 at t = 2</i>, <i>evolute of the parabola y^2 = 2px</i>. <i>Unit tangent</i> and <i>tangent vector</i> ask for T.</li>
      </ul>

      <h3>Where a function increases and decreases</h3>
      <p>${c('monotone(f, x)')} gives the open intervals on which f <b>increases</b>, those on which it <b>decreases</b>, and any on which it is constant. The sign of f′ can change only where f′ = 0, where f′ has no value, and where the domain ends or breaks, so one value of f′ between two such points decides. The variable may be left out when f has only one letter.</p>
      ${exs('monotone(x^3-12*x)', 'monotone(x^2/(x-1), x)', 'monotone(log(x)/x)', 'monotone(abs(x+1)+abs(x-3))', 'monotone(cos(x))', 'monotone(x^2-2*b*x, x) for b>0')}
      <ul>
        <li>Two intervals on which f goes the same way are one when f has a value at the point between them and keeps going that way through it: x³ increases on the whole line, though its derivative is 0 at 0. Where f has no value they stay apart: 1/x decreases on (−∞, 0) and on (0, ∞), but not on the two together.</li>
        <li>When the points repeat, as for cos x, the intervals are given for every whole number ${c('k')}.</li>
        <li>For the real cube root of a negative number, type ${c('sign(x)*abs(x)^(1/3)')}: ${c('cbrt(x)')} and ${c('x^(1/3)')} have no real value for x &lt; 0.</li>
      </ul>
      <h3>Largest and smallest values</h3>
      <p>${c('extrema(f)')} finds maxima, minima and saddle points of a function of up to four variables. Conditions go after the variables: equations, or inequalities for a region. When the function and an equation both repeat, as with ${c('sin')} and a line ${c('x-y=pi/3')}, the points are given for every whole number ${c('k')}.</p>
      ${exs('extrema(x^3-3*x+y^2)', 'extrema(x^4+y^4-4*x*y)', 'extrema(x+y, [x,y], x^2+y^2=1)', 'extrema(x^2+2*y^2, [x,y], x^2+y^2<=1)', 'extrema(x*exp(-x))', 'extrema(abs(x-1)+abs(y+2))', 'extrema(a*x^2+b*y^2, [x,y], x^2+y^2=1)', 'extrema(sin(x)^2+sin(y)^2, [x,y], x-y=pi/3)')}
      <ul>
        <li>Without conditions, a maximum or minimum is compared only with the values close by.</li>
        <li>On a region with an end, the answer is the largest and the smallest value of all, found inside, on the edges (by Lagrange's method) and at the corners. If a value is approached but not reached, as on x² + y² &lt; 1, the page says so.</li>
        <li>Functions may have corners: |x|, ${c('max(x,y)')} and ${c('min(x,y)')}, with up to four |…| and none inside another. If the best value is reached on only a part of an edge, the page says so and gives no answer.</li>
        <li>When the answer depends on the letters, one case is shown with its condition, such as a &gt; b, and the others are buttons under <b>Other cases</b>.</li>
        <li>With one or two variables and no other letters, a picture shows the points: ▲ maximum, ▼ minimum, ◆ saddle point.</li>
        <li>A function that repeats, such as sin x + sin y, needs a region.</li>
      </ul>`],

    ['plots', 'Plots', `
      <p>${c('plot(f, x, from, to)')}, or ${c('plot(f, x)')} for x from −5 to 5. Up to four functions at once, in square brackets. Other letters need a value after ${c('for')}.</p>
      ${exs('plot(sin(x), x, -pi, pi)', 'plot([sin(x), cos(x)], x, 0, 2*pi)', 'plot(tan(x), x, -3, 3)', 'plot(sin(a*x), x, 0, 3) for a=2', 'plot(J(0, x), x, 0, 20)')}
      <p>${c('contour(f)')} draws a function of two variables by <b>contour lines</b>, along which its value stays the same, and ${c('field([P, Q])')} draws a <b>field</b> by arrows. To choose the part shown, add ${c('[x, from, to]')} and ${c('[y, from, to]')}.</p>
      ${exs('contour(x^2-y^2)', 'contour(sin(x)*cos(y), [x,-4,4], [y,-2,2])', 'field([-y, x])', 'field([y, -sin(x)], [x,-6,6])')}
      <p>Inequalities in two unknowns are drawn as a <b>shaded region</b>. Type them as they are when the letters are x and y, or put them in ${c('plot(…)')}. To choose the part shown, add it in square brackets.</p>
      ${exs('x+y<4, y>x^2', 'plot(1<x^2+y^2<=4, x<1)', 'plot(x^2+y^2<a^2, x>0) for a=2', 'plot(sin(x*y)>0, [x,-4,4], [y,-3,3])')}
      <ul>
        <li>In a shaded region, a dashed line does not belong to it and a solid one does. Below the picture are its limits, its corners and its area, when they can be worked out.</li>
        <li>Move the pointer over the plot, or tap it, to read the values at that point. Click the plot and use the <kbd>←</kbd> <kbd>→</kbd> keys to step along it.</li>
        <li><b>Save picture</b> keeps it as SVG, which stays sharp at any size, or as PNG, for slides and documents. It is saved in the colours you see, light or dark.</li>
        <li>Open <b>Values</b> below the plot for eleven evenly spaced points.</li>
        <li>The line breaks at poles, such as those of tan x, and is left out where the function is not real, such as sqrt(x) for x &lt; 0.</li>
        <li>The vertical range is chosen to show the shape and may leave out the tails of very large values.</li>
      </ul>
      <p>Answers that are functions of one variable come with a plot: a Taylor series beside its function, derivatives, antiderivatives, inverse Laplace transforms, and solutions of differential equations once the starting values fix every constant.</p>
      <p>Plots are drawn in the page and work offline.</p>`],

    ['answer', 'Reading an answer', `
      <p>An answer has four parts: the result, the conditions under which it holds (if any), <b>How it was found</b>, and <b>Check</b>. Many answers also have <b>Worked steps</b>.</p>
      <h3>Conditions and special cases</h3>
      <p><b>Holds when</b> gives the conditions on the letters, some found by comparing the answer with numbers at many values. When an answer holds only under a condition of its own, such as a &gt; 0 where a may be any real number, the solver also solves the rest of the range and joins the two answers: ${c('limit(atan(a*x), x, oo) for a real')} gives π sign(a)/2. <b>Other cases</b> lists values the answer does not cover, such as a = b: click one to solve that case. You can also type it: ${c('int(sin(a*x)*sin(b*x), x, 0, pi) for a=b')}. If the answer fails at some values and no simple condition explains them, it is marked <b>Partly checked</b> and names one such value.</p>
      <h3>The label</h3>
      ${rows([
        [mk('ok', 'Checked twice'), 'the answer agreed with two separate numerical calculations'],
        [mk('ok', 'Checked'), 'the answer agreed with one numerical calculation. A matrix of plain numbers gets this label, because doing the same exact test twice adds nothing'],
        [mk('part', 'Partly checked'), 'the answer agrees with numbers at some values of the letters and fails at others. The note names one where it fails'],
        [mk('part', 'Number only'), 'no formula passed the check, but the value could be computed numerically and is given'],
        [mk('part', 'Numerical solution'), 'no formula for the solution of a differential equation passed the check, so it was calculated from its starting values by two methods that agree'],
        [mk('part', 'No finite value'), 'the integral or sum diverges'],
        [mk('part', 'Not solved'), 'no answer passed the check in the time allowed'],
      ])}
      <p>What was checked depends on the problem: the value of the integral or sum computed numerically; the transform's defining integral; the derivative of an antiderivative; every solution put back into its equation; a solution of a differential equation or system put into the equations with numerical derivatives and compared with a numerical solution; matrix answers tested with plain numbers (A·A⁻¹ = I, A·v = λv). The table under <b>Check</b> shows the numbers that were compared.</p>
      <p>A numerical check is strong evidence, not a proof. In the solver's tests, which include thousands of deliberately damaged answers, no answer that was wrong on every test value was labelled as checked. Answers that are wrong only in a special case have slipped through and led to stricter checks. The latest: until 20 December 2026 both checks of a limit looked only at whole-number steps, so a wrong answer such as 0 for sin(πx) as x → ∞ would have been accepted.</p>
      <h3>Unconfirmed formula</h3>
      <p>When ${ED.unconfirmedFrom} gave a formula that did not pass the check, it is shown under <i>Unconfirmed formula</i>, so you can see it, but do not rely on it.</p>
      <h3>How it was found</h3>
      <p>The steps, such as a substitution, and where the answer came from: ${ED.foundFrom}</p>
      <h3>Worked steps</h3>
      <p>For integrals (double and triple ones too), derivatives, limits, equations, differential equations, matrices, Taylor series, sums, Laplace, Fourier and Mellin transforms, and factoring, expanding and simplifying, the answer may also come with <b>Worked steps</b>: one way to reach it by the usual rules, such as integration by parts, the chain rule, L'Hôpital's rule, factoring, squaring both sides, the characteristic equation, row reduction with every row operation, known series put together by substitution, multiplication or division, geometric and telescoping sums, values such as ζ(2) = π²/6, the shift, derivative and delay rules for Laplace transforms, one period of a periodic function, partial fractions, fractional powers, delayed terms one at a time, and the derivative for a logarithm for the inverse transform, the real or imaginary part of a Gamma integral (in polar form for any power), a cut-off by a step, a one-sided integral or a shift for Fourier transforms, differentiating with respect to k, the Gamma and Beta integrals, a geometric series or integration by parts for Mellin transforms, a difference of squares or cubes, grouping, the rational roots of a polynomial, the binomial theorem, cancelling a common factor, and for definite integrals the Gamma and Beta integrals, a series integrated term by term, or the residue theorem, differentiating under the integral sign, or the substitution x → c/x; for antiderivatives also the reduction formula for sec<sup>n</sup> x, integration by parts that brings the integral back, and t = tan(x/2); and for sums also the digamma function, the expansion of coth, and finite sums of sines and cosines. The steps are worked out with SymPy. They are shown only when the result they reach agrees with the checked answer, so they never contradict it. For other kinds, each statement of the form A = B that can be read back, with only numbers, the problem's own letters or letters the steps bring in, is tested by putting numbers in, and a definite integral in it is calculated numerically. For differential equations each statement on the way is tested as well, by putting numbers in: a general solution into the equation, roots into the characteristic equation, constants into the conditions, eigenvectors into the matrix. A line below the heading says how many were tested; steps with a statement that fails are not shown at all. Click <b>Show how</b> to open the smaller steps.</p>
      ${ED.citedSteps}
      <h3>Copying</h3>
      <p><b>Copy LaTeX</b> copies the problem and answer for a paper; <b>Copy text</b> copies the answer in the same plain form you type, ready to paste back into the box. <b>SymPy</b> copies Python code that defines the answer in SymPy (with <code>from sympy import *</code> and the letters it uses), and <b>Maxima</b> copies it as Maxima input, such as <code>answer: %pi**2/6;</code>. Each appears only when that program has names for everything in the answer.</p>
      <p>At the end of an answer, <b>Whole solution</b> copies everything (the problem, the answer, how it was found, the worked steps and the check) as Markdown or as a LaTeX document ready to compile, or prints it: the printout leaves out the buttons, the examples and the history, and opens every step.</p>
      <h3>History</h3>
      <p>Under the examples, <b>History</b> lists your last 20 problems with how each ended and its answer. Click one to solve it again, or press <b>×</b> beside it to remove only that one; <b>Undo</b> brings it back. The list is kept only in this browser; <b>Clear</b> empties it.</p>
      <h3>Waiting for a turn</h3>
      <p>The solver works on two problems at a time, for example from two browser tabs. A further problem waits in line and starts as soon as one of them finishes; the page shows its place. <b>Stop</b> takes it out of the line.</p>`],

    ['trouble', 'When something goes wrong', `
      ${rows([
        ['Not readable yet: …', 'The message under the box says what is missing, such as a bracket that is not closed. The problem appears in ordinary notation once it is readable.'],
        ['this kind of problem is not known', 'The input must start with one of the commands in this guide, or be an equation, an inequality or a matrix expression. Check the spelling: ' + c('int') + ', not ' + c('integrate') + '.'],
        ['Not solved', 'Try adding conditions on the letters (' + c('for a>1') + '), splitting the problem, or a simpler special case. Answers often need to know a sign.'],
        ['The problem is shown differently from what you meant', 'Add brackets or stars until it is shown right before you solve. If you used ' + c('e') + ' or ' + c('i') + ' as a letter, it was read as a number; use another letter.'],
        ['The solver is not running', 'Start it as in <a href="#help/start">Getting started</a>, then press <b>Try again</b>.'],
        ['The solver stopped', 'Start it again in Terminal and reload the page.'],
      ])}
      <h3>What it does not do</h3>
      <p>Partial differential equations, formulas for nonlinear systems of differential equations that cannot be taken one equation at a time (such as predator and prey, which is calculated with numbers instead), three-dimensional plots, and step-by-step working in the textbook sense. Numerical answers are only given when no formula is found.</p>`],

    ['inside', 'How the solver works', `
      <p>This part is for readers who want to know what happens behind the page, or to change the solver. One idea runs through it: <b>an answer may come from anywhere, but it is only shown as checked when numbers agree with it.</b> ${ED.proposers} separate numerical methods decide.</p>
      ${fig('overview', ED.overviewCaption + ' on your computer: the page talks only to the solver server at 127.0.0.1, which asks the engines and checks what they offer.')}
      <h3>Solving one problem</h3>
      ${fig('solve', 'One problem, from the text to the answer. All engines work at the same time; each candidate answer is checked with numbers, then by a second calculation that shares nothing with the first. An answer that fails either check is never shown as checked.')}
      <ol>
        <li><b>Read.</b> The text is parsed by the solver's own reader (plain text or LaTeX), never run as code. Letters get their assumptions (positive unless you say otherwise) and the problem gets its kind.</li>
        <li><b>Propose.</b> The engines for that kind start at once, each in its own process. ${ED.proposeStep}</li>
        <li><b>Check.</b> Each candidate is compared with a numerical calculation at several test values of the letters. For an integral, the integral itself is computed with mpmath; for a derivative, it is differentiated numerically; for an equation, the solution is put back.</li>
        <li><b>Confirm.</b> A candidate that passes is checked again by a different method: Arb's rigorous integration, Maxima's QUADPACK rules, a second summation method, differentiation along a small circle, or a numerical solution of the differential equation.</li>
        <li><b>Choose and present.</b> The solver waits 2 seconds after the first confirmed answer for a simpler one, then tidies the formula (and checks the tidier form again), writes the steps, works out step-by-step rules where it can (shown only if they reach the same answer), and adds a plot where it helps.</li>
      </ol>
      <h3>Kinds of problems and their checks</h3>
      <div class="tw"><table class="htab kinds"><thead><tr><th>Kind</th><th>Engines</th><th>Check</th><th>Second check</th></tr></thead><tbody>
        <tr><td>Definite integral</td><td>${ED.engines.definite}</td><td>integral computed with mpmath, with care for tails and divergence</td><td>Arb, or Maxima's QUADPACK</td></tr>
        <tr><td>Double and triple integral</td><td>one integral at a time (${ED.engines.multiple}), as typed, in the other order, or in polar coordinates</td><td>integral computed in the order typed, with a tanh-sinh rule</td><td>Gauss's rule on the unit square, with the variables in the opposite order</td></tr>
        <tr><td>Integral over a region</td><td>the same, after the limits are worked out from the inequalities; also polar, cylindrical and spherical coordinates</td><td>integral computed over limits that agree with the inequalities at sample points</td><td>Gauss's rule, with the limits worked out again in other coordinates or another order</td></tr>
        <tr><td>Indefinite integral</td><td>${ED.engines.indefinite}</td><td>derivative of the answer equals the integrand</td><td>change between two points equals the definite integral</td></tr>
        <tr><td>Sum</td><td>${ED.engines.sum}</td><td>sum added up after a convergence test</td><td>a second summation method</td></tr>
        <tr><td>Transform</td><td>${ED.engines.transform}</td><td>the defining integral computed numerically</td><td>Arb, or Maxima's QUADPACK</td></tr>
        <tr><td>Inverse Laplace</td><td>${ED.engines.ilaplace}</td><td>Laplace transform of the answer equals the given function</td><td>numerical inversion of the function</td></tr>
        <tr><td>Derivative, limit, series</td><td>SymPy, Maxima</td><td>numerical derivative, limit or Taylor coefficients</td><td>along a small circle, or points approaching the limit along ten different paths</td></tr>
        <tr><td>Convergence of a series</td><td>the usual tests, one after the other</td><td>the size of the terms measured far out, and whether neighbours cancel</td><td>the sum added up, where that is possible</td></tr>
        <tr><td>Fourier series</td><td>integration by parts, piece by piece</td><td>the mean and the coefficients for ten n, integrated numerically</td><td>Parseval's equation</td></tr>
        <tr><td>Simplify, factor, expand</td><td>SymPy, Maxima</td><td>equal values at test points</td><td>SymPy shows the difference is zero</td></tr>
        <tr><td>Equations</td><td>a search for every real solution, SymPy, Maxima</td><td>every solution put back</td><td>for a polynomial, no root missing; otherwise interval arithmetic shows that no real solution between −50 and 50 is left out, or a second search finds none</td></tr>
        <tr><td>Inequalities</td><td>signs between the points where the sides are equal, SymPy</td><td>the inequality tried at several thousand numbers and close to each end</td><td>a close look around every point where the sides are equal</td></tr>
        <tr><td>Domains</td><td>signs between the points where a part of the function stops having a value</td><td>the function worked out at several thousand numbers and close to each end</td><td>a close look around every point where a part stops having a value</td></tr>
        <tr><td>Differential equation</td><td>trial solutions, separating variables and substitutions, SymPy, Maxima</td><td>equation, conditions and number of constants</td><td>a numerical solution of the equation</td></tr>
        <tr><td>System of differential equations</td><td>eigenvalues, or one equation after the other; SymPy, Maxima</td><td>equations, conditions and number of constants</td><td>a numerical solution of the system</td></tr>
        <tr><td>Matrix</td><td>SymPy, Maxima</td><td>tests with plain numbers, such as A·A⁻¹ = I</td><td>with letters: new values, 60 digits</td></tr>
        <tr><td>Gradient, divergence, curl, potential</td><td>the definition, with SymPy's derivatives</td><td>difference quotients of what you typed</td><td>Cauchy's integral along small circles, at other places</td></tr>
        <tr><td>Line and surface integral, flux, circulation</td><td>written as an ordinary integral, then as for that kind</td><td>as for that integral, and its integrand compared with difference quotients</td><td>as for that integral</td></tr>
        <tr><td>Where a function increases and decreases</td><td>signs of the derivative between the points where it is 0 or has no value</td><td>the values of the function rise or fall one after another at many points along each interval; no point of the domain left out</td><td>the derivative worked out numerically along each interval</td></tr>
        <tr><td>Largest and smallest values</td><td>points where all derivatives are 0, Lagrange's method</td><td>many places close to each point and all over the region; a search for missing points</td><td>interval arithmetic over boxes</td></tr>
        <tr><td>Plot</td><td>none</td><td colspan="2">points worked out with mpmath, refined where the curve bends</td></tr>
      </tbody></table></div>
      <h3>Processes</h3>
      ${fig('processes', 'Processes. Each problem runs in its own process, so a slow or stuck engine cannot hold up the page, and Stop simply ends that process. A spare process is kept loaded so the next problem starts at once.')}
      <h3>Where things are</h3>
      ${rows([
        ['web/', 'the site: ' + ED.webFiles.map(([f, w]) => c(f) + ' (' + w + '), ').join('') + c('solve.js') + ' (Solver page), ' + c('plot.js') + ' (plots), ' + c('help.js') + ' (this guide), ' + c('arch.js') + ' (these diagrams), ' + c('topic.js') + ' (topic pages), ' + c('answer.js') + ' (compares typed answers)'],
        ['Start solver.command', 'runs ' + c('solver/start.py') + ', which starts the server and opens the page'],
        ['gr/server.py', 'the local web server, the desk that hands out problems, and the processes'],
        ['gr/reader.py', 'turns text into a problem; ' + c('plain.py') + ' and ' + c('latex.py') + ' read the maths'],
        ['gr/types/', 'one file per kind of problem: how it is read, shown and checked'],
        ['gr/engines/', 'the engines: ' + c('sympy_engine.py') + ', ' + c('maxima_engine.py') + ', ' + c('trial.py') + ' (linear differential equations by a trial solution), ' + c('separate.py') + ' (nonlinear ones by separating variables or a substitution), ' + c('system.py') + ' (systems of differential equations), ' + c('closed.py') + ' (integrals of logarithms by the Beta function, sums of logarithms, and sums of a polynomial times a power, such as (k+1)x^k), ' + c('roots.py') + ' (every real solution of an equation)'],
        ['gr/roots.py, trig.py, rootsystem.py', 'the search for every real solution, trigonometric equations, and whether the solutions of a system are complete'],
        ['gr/inside.py', 'equations such as cos(1/x) = 0, solved for the expression inside first'],
        ['gr/bare.py', 'problems typed without a command, turned into ' + c('solve') + ' or ' + c('dsolve')],
        ['gr/isolate.py', 'interval arithmetic: no real solution between −50 and 50 is left out'],
        ['gr/regions.py, nested.py', 'double and triple integrals: the routes to a formula, and the two ways to calculate them'],
        ['gr/areas.py', 'a region given by inequalities, described by limits and compared with the inequalities'],
        ['gr/types/shaded.py', 'inequalities in two unknowns, drawn as a shaded region'],
        ['gr/types/stepwise.py', 'Euler’s method and Runge–Kutta, step by step'],
        ['gr/types/flow.py', 'direction fields, phase portraits and equilibria'],
        ['gr/types/maps.py', 'contour lines, fields, regions and paths in two variables, drawn as pictures'],
        ['gr/inequality.py', 'inequalities: the points where they can change, the cases for letters, the steps'],
        ['gr/scope.py, odemore.py', 'for which values an answer holds, special values of letters, solutions of differential equations lost by dividing'],
        ['gr/types/vector.py', 'gradient, divergence, curl, potentials, line and surface integrals; ' + c('worked_vector.py') + ' has the steps'],
        ['gr/convergence.py, fourier.py', 'the tests for convergence with their numerical check, and Fourier series'],
        ['gr/extrema.py', 'largest and smallest values: the points, their kinds, the steps'],
        ['gr/numsolve.py', 'differential equations calculated from their starting values'],
        ['gr/formulas.py, topics.py', 'the topic pages: with ' + c('coordinates.py') + ' and ' + c('theorems.py') + ' they test each formula, solve each example and write ' + c('web/topics.js') + ' and ' + c('web/topics/') + ' from the texts in ' + c('topics/')],
        ['gr/solve.py', 'runs the engines side by side and keeps the best-checked answer'],
        ['gr/quad.py, second.py', 'the numerical integrals: mpmath first, Arb second'],
        ['gr/present.py', 'tidies the answer, writes the steps, adds the plot'],
        ['gr/stepcheck.py', 'tests each statement of the steps for differential equations, read back from what the page shows'],
        ['gr/worked.py', 'the worked steps: integration rules, derivative rules, L\'Hôpital, factoring, the characteristic equation, cofactors'],
        ['gr/worked_series.py', 'worked steps for Taylor series, sums and Laplace transforms'],
        ['gr/worked_algebra.py', 'worked steps for factoring, expanding and simplifying'],
        ['gr/worked_indefinite.py', 'more antiderivatives: reduction formulas, parts that loop, t = tan(x/2), product to sum'],
        ['gr/worked_sums.py', 'more sums: finite trigonometric and arithmetic-geometric sums, coth, dilogarithm, roots of unity'],
        ['gr/worked_definite.py', 'worked steps for definite integrals (Gamma, Beta, series, residues, symmetry) and for Fourier and Mellin transforms'],
        ['gr/extras/', 'extra engines: each package there is asked alongside the solver\'s own, and its answers are checked the same way (see its ' + c('__init__.py') + ')'],
        ...ED.ownFiles,
        ['solver/tests/', 'the tests; ' + c('quick.py') + ' runs the quick ones'],
      ])}`],
  ];

  function open(main, part) {
    document.title = 'Help · Solver · ' + GR.name;
    main.innerHTML = `<div class="col solvepg helppg"><p class="crumb"><a href="#solve">← Solver</a></p><h1>How to use the solver</h1>
      <p class="lead">The solver works out integrals, sums, transforms, derivatives, limits, series, equations, differential equations and matrix problems, draws plots, and checks every answer with numbers.</p>
      <nav class="htoc" aria-label="On this page">${PARTS.map(p => `<a href="#help/${p[0]}">${E(p[1])}</a>`).join('')}</nav>
      ${PARTS.map(p => `<section id="h-${p[0]}"><h2>${E(p[1])}</h2>${p[2]}</section>`).join('')}</div>`;
    main.querySelector('.helppg').onclick = e => { if (e.target.closest('[data-run]')) Solve.soon() };
    const n = part && document.getElementById('h-' + part); if (n) n.scrollIntoView(); else scrollTo(0, 0);
  }
  return { open, parts: PARTS };
})();
