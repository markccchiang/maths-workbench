# The tests

You don't need to run these to use Maths Workbench: they run on Linux and Windows on GitHub after every change, and on a Mac
before it. Run them if you change the solver, or want to see that it works on your computer.

## Run them

They need Node.js as well as the solver's own setup. From the `solver` folder:

    .venv/bin/python tests/quick.py

(on Windows: `.venv\Scripts\python tests\quick.py`). This takes about thirty minutes, or longer on a slower computer.
Each test file prints `passed ...` when it is done, and the run ends with `all quick tests passed`.

On a computer with many cores, `tests/quick.py --jobs 4` runs four test files at a time, in about a third of the time
(12 minutes instead of 32 on a 10-core Mac). The extra load can make a test with a time limit fail on a slower computer,
so if one fails, run the tests again the normal way before taking it as a real failure.

In Docker, after building the image as [the README](../../README.md#docker) says (about forty minutes):

    docker run --rm maths-workbench .venv/bin/python tests/quick.py

## What they do

They solve several hundred problems, compare each result with the last accepted one in `solved.json`, and check that
damaged answers are turned down. Some lines they print are expected, such as the list of integrals that the number check
is meant to leave unsettled.
