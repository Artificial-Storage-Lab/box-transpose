# paper

LaTeX source for the box transpose write-up, set up for terminal editing.

The document is the **project report**, structured to the course's report
requirements (`Project_Report.pdf`): 11 point, single spaced, at least eight
pages, nine sections in a fixed order. The proposal was a separate deliverable
and is no longer built from this tree.

| Requirement | Section | Holds |
| --- | --- | --- |
| 1. Title page | `sections/0-title` | title, team, one line of roles each |
| 2. Abstract | `box-transpose.tex` | |
| 3. Introduction | `sections/1-introduction` | background, motivation, the problem, related work |
| 4. Problem definition | `sections/2-problem` | system model, assumptions, formal definition, NP-hardness proof |
| 5. Solution | `sections/method/` | box swaps, cycle following, the search, pseudocode, time and memory complexity |
| 6. Performance evaluation | `sections/evaluation/` | setup, every table, the measured limits, discussion |
| 7. Prognosis | `sections/6-prognosis` | unfinished milestones, difficulties, lessons |
| 8. Conclusion and future work | `sections/7-conclusion` | |
| 9. References | `refs.bib` | |
| Appendix A | `sections/appendix-shapes` | proof of the shape enumeration, Equation (eq:shapes) |
| Appendix B | `sections/appendix-roles` | each member's responsibilities in full |

## Build

```bash
make              # pdflatex -> bibtex -> pdflatex x2, writes box-transpose.pdf
make verify       # regenerate numbers, check for typed-in ones, then build
make defs         # just regenerate the numbers
make audit        # just check that no number was typed into the prose
make watch        # rebuild on edit, 2s poll
make clean        # drop .aux/.log/.bbl, keep the PDF
make distclean    # also drop the PDF
```

`make verify` is the one to run before committing. Plain `make` builds
whatever is on disk and will happily typeset numbers that no longer match the
data.

`make` after `make clean` will say "nothing to be done", because `clean` leaves
`box-transpose.pdf` in place and Make sees it as current. Use `distclean` when
you want a build from nothing.

## Layout

```
box-transpose.tex skeleton only: packages, generated macros, section order
sections/         the writing, one file or folder per section
  0-title.tex            team and responsibilities
  1-problem-statement.tex
  2-method/
    main.tex             prose
    2-tab-planners.tex   a table's float, caption and label
    2-fig-steps.tex      a figure's float, caption and label
    _generated/          numbers written by scripts -- do not edit
  3-simulation-setting.tex
  4-milestones/
    main.tex
    4-tab-timeline.tex
    _generated/
pipeline/         turns raw_data/ and src/ into those numbers
                  (see pipeline/readme.md)
refs.bib          bibliography (plain.bst)
figures/          figure sources and generated PDFs
role-model/       a separate, finished paper kept here to read. Not built by
                  this Makefile and not modified -- see its do_not_modify.md
style/
  usenix-2020-09.sty   USENIX two-column style
  packages.tex         package preamble
  layout.tex           float, section-depth and column settings
  macros.tex           \capheadline, \placeholder, \pname, \aname
  algorithms.tex       breakable pseudocode listings
```

`box-transpose.tex` holds no prose and no numbers. Sections `\input` from the
root, so paths inside them start at `paper/`, not at their own folder.

## Numbers

You write the words, scripts write the numbers. Every quantity the prose
states is a macro written by a generator under `pipeline/`, reading either
`raw_data/` or the constants in `src/_plan.py`. `make audit` fails if a digit
shows up in prose that no generator or `allowed.txt` entry accounts for.
Details in [`pipeline/readme.md`](pipeline/readme.md).

Section 2.3 is the worked case: the planner sweep in `experiments/plan_sweep/`
feeds a claim, a table and a figure, all from the same file. The milestone
table is generated too, from a schedule declared in its own renderer rather
than from measured data -- see `pipeline/tables/gen_table_timeline.py`.

## Floats wider than a column

A USENIX column is 241pt. `tabular*` fills the width you give it and
**overflows silently** past it -- no Overfull warning -- so a table that is too
wide overprints the neighbouring column instead of complaining. Both tables
here are `table*` for that reason. Measure before assuming one fits:

```bash
grep -n 'begin{table' sections/*/*.tex
```

## Style files

`style/` is carried over unchanged from the smartcontiguous paper, so this
document lays out identically to that one. Each file explains its own settings
in comments — several encode fixes for specific failures (link boxes spanning a
column break, float pages ignoring `[t]`, stealth arrowheads reading as blobs).
Read those before changing anything there.

## Drafting

`\placeholder{...}` renders a boxed, deliberately loud marker so an unwritten
section cannot be mistaken for finished prose. Find them all with:

```bash
grep -rn placeholder sections/
```

Delete every call, and the macro itself, before submission.

## Toolchain

The base image (`nvcr.io/nvidia/pytorch`) ships no LaTeX, so the `Dockerfile`
installs it — six TeX Live packages plus `poppler-utils`, about 0.3&nbsp;GB. The
set was derived by tracing every file this paper's build loads back to its
owning package, so it is what the preamble needs and nothing more. Two of those
are easy to get wrong if you ever prune the list:

- `texlive-science` — not obvious from the name, but it owns `algorithm.sty`
  and `algpseudocode.sty`.
- `texlive-pictures` — supplies `arrows.meta` at the pgf layer
  (`pgflibraryarrows.meta.code.tex`); there is no tikzlibrary file by that name,
  so a search for one turns up empty even though the library works.

`latexmk`, `inotifywait` and `texcount` are deliberately absent. The Makefile
drives the passes by hand and polls mtimes instead of depending on them, so
nothing here breaks if you rebuild the image without adding them.
