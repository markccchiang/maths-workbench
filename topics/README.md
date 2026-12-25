# Topic pages

One text file for each page. `solver/gr/topics.py` tests them and writes `web/topics.js` (for lists and search) and `web/topics/`, one file for each page:

    cd solver
    .venv/bin/python -m gr.topics            # test what changed, and write the pages
    .venv/bin/python -m gr.topics --check    # only say whether web/topics.js is up to date

All text is written for these pages, from general knowledge. Nothing is copied from a book, and no book's choice, order or numbering is followed.

## The format

The file starts with lines `key: text`: `id` (the address, never changed later), `title`, `group`, `order` (a number), `short` (one line for lists and search), `words`
(other words people search for), `keys` (buttons of the calculator, separated by `;`, with `|` where the cursor goes). Then come the sections, each under `## Title`.

| In a section | What it is |
|---|---|
| a paragraph, lines starting with `- ` | text. `$…$` is a formula, `**…**` is bold, a command between backquotes is a link that solves it, `[[id]]` is another page, `[text](https://…)` a source that opens only on a click |
| `identity: …`, `value: …`, `functions: …`, `coordinates: …`, `integral: …`, `rule: …` or `extremum: …` | a formula of that kind. Below it, indented: `name:`, `try:` (a command), `note:`, `words:`, `fails:` (a place outside the conditions, where the formula must not hold) |
| `example: …` | a command that is solved when the pages are written, shown with its steps; `title:` and `note:` below it |
| `exercise: …` | a pattern for random problems, with `{a}` where a number goes. Below it: `title:`, `with: a = 1..4; b = -3..3` (never 0), `hint:`, and if wanted `ask:` (the question in words) and `pick: value` (for `extrema` with one value: ask for that value), `pick: radius` (for `converges` with x), or `pick: mean`, `a` or `b` (for `fourierseries`). For `converges` without x the reader chooses the verdict, and for `field` with one equilibrium its kind. Five problems are made and solved when the pages are written; the page compares a typed answer by numbers |
| `picture: …` | a command whose picture is shown; `note:` is its caption |

How formulas are written and tested is told at the top of `solver/gr/formulas.py`. Each is written once, so the page shows what was tested. Every command on a page is solved as well.
A numerical test is strong evidence, not a proof, and it says nothing about the sentences: a person has to read those.
