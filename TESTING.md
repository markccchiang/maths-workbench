# Trying Maths Workbench

Thank you for trying it. This page says what to try and how to tell us what went wrong. It takes about ten minutes to set
up, and you can stop whenever you like.

## Before you start

Set it up as [the README](README.md#set-it-up) says, and start it (on a Mac, double-click `Start solver.command`). The page
opens in your browser.

Everything runs on your own computer. The server listens only on 127.0.0.1, and the page sends nothing to the internet,
so the problems you type stay with you, unless you put them in a report yourself.

## What to try

Use it on problems from your own work or courses, typed the way you would naturally write them. That is the most useful
test. **How to use the solver**, on the page, lists every command with examples you can click. Some ideas:

- integrals: indefinite, definite, improper, with letters and conditions (`int(exp(-a*x^2), x, -oo, oo) for a>0`), double
  and triple integrals, and integrals over regions given by inequalities
- sums and series, limits, Taylor and Fourier series
- Laplace, Fourier and Mellin transforms and their inverses
- differential equations and systems, with or without initial conditions
- equations, inequalities, and matrix problems
- plots, and the worked steps of an answer
- the topic pages, and their exercises, which accept an answer in any equivalent form

## What the page tells you

Each answer is compared with numerical calculations. **Checked twice** means two separate numerical methods agree with
it, and **Checked** means one does. That is strong evidence, not a proof. When the solver finds no answer it can check, it
says so, and gives a number where it can. That is not a mistake. But please tell us about an answer that is wrong,
especially one marked as checked.

## Telling us what went wrong

Open an issue on the project's GitHub page, with the **Problem report** form, or send the same details another way if you
prefer. Please give:

1. **What you typed**, exactly, copied from the box.
2. **What you got**: the answer or message, or a screenshot.
3. **What you expected**, and where it comes from (a textbook, another program, your own working), if you know it.
4. Your computer and browser, as in "macOS 15, Safari".

Anything else is welcome too: a step you could not follow, a command you expected to exist, a page that was slow or
confusing, or a problem it should have solved and did not.
