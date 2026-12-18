# AI Usage

I used Claude (Anthropic) as an assistant throughout this project.

## What I decided myself

- The research question, and defining treatment by trip destination (trips into the Congestion Relief Zone vs. trips to stations outside Manhattan).
- Which methods, baselines and falsification checks to use, following my approved proposal.
- How to interpret the results and what to conclude.
- The README text (Claude gave me a first draft; I rewrote and edited it).

## What Claude helped with

- Writing the code: downloading data from NY Open Data, building the matrices, implementing hard-impute, soft-impute, ALS and the difference-in-differences baseline, the placebo tests, and the figures.
- Debugging. For example, Claude found that soft-impute without fixed effects was heavily biased (+140% on the test block), so we added flow and time fixed effects as in Athey et al. (2021). Claude also added safeguards when hard-impute diverged.
- Rebuilding the analysis in the 2 × 3 structure my professor suggested after the presentation.
- Formatting the Beamer slides and the LaTeX report, explaining results so I could present them, and organizing this repository with the reproduction script.

## How I checked the work

I went through the numbers in the tables and figures against the result files, asked Claude to explain each step and check I understood it, and decided myself which results to report and how to describe them.
