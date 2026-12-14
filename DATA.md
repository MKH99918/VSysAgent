# Data and protocols

## Archived evidence

data/outcomes.csv has 4,600 rows across 30 configurations, not 4,600 independent tasks.
run is the key into data/manifest.json. task_id is matched within a benchmark.
passed is the final binary class outcome. public_passed is defined only for local
ClassEval-TDD runs. route records full_sysml or no_sysml for the adaptive
workflow; blanks do not encode a decision. The manifest records the SHA-256 of
each original result file for provenance. Those original files contain test code
and model responses and are not distributed here.

ClassEval and ClassEval-Pro use the same tests for feedback and scoring.
Remote ClassEval-TDD runs use the private suite for both. Local ClassEval-TDD
uses public tests for repair and stopping, then private method and class tests
for final scoring. Public results are 41/100 and 50/100. Private results are
32/100 and 38/100 for direct generation and VSysAgent respectively.
Do not interpret remote versus local scores as a controlled effect of deployment.

## Inputs for fresh inference only

Download the original files and keep their bytes unchanged. Input paths and
SHA-256 values are recorded in data/manifest.json. A different version or
newline conversion can fail the checksum. Use the original revision if available.

| Source | Relative file path |
|---|---|
| [ClassEval](https://github.com/FudanSELab/ClassEval) | data_classeval_repo/data/ClassEval_data.json |
| [ClassEval-TDD](https://arxiv.org/abs/2602.03557), [authors' artifact](https://anonymous.4open.science/r/ClassEval-TDD-C4C9/) | classetdd_src/ClassEval-TDD.json |
| [ClassEval-Pro](https://github.com/ian-Kappa/ClassEval-Pro) | classevalpro_src/ClassEval-Pro-main/data.json |

Follow upstream setup instructions for task-specific packages. ClassEval tasks
can require libraries such as numpy, pandas, Pillow, nltk, openpyxl, scipy,
Beautiful Soup, gensim, PyPDF2 or reportlab. Record the installed packages,
model snapshot and service date when comparing a new run. No benchmark
solutions, private tests, raw prompts with task text or provider secrets are
needed for the offline audit.

## Analysis

no_sysml denotes the direct one-round baseline, no_diagram the iterative
diagram-free variant. single_agent is the shared conversation variant.
no_feedback uses a single implementation after modeling. The full workflow
and Reflexion allow up to six coding rounds. The paper uses a standardized
robust score with k = 3.5 estimated separately from each batch of specifications.
Feature weights appear in COMPLEXITY_WEIGHTS in generate_feedback.py.

Pass rates count a class only if its suite passed. Macro averages give equal
weight to datasets. All differences are computed before rounding. Table 5
uses variant minus full. The first two columns of reports/paired.csv identify
the full and comparison settings. The four following counts partition all
paired tasks. Exact two-sided McNemar p-values use the discordant pairs and
are unadjusted. reports/local_tdd.csv separates public and private outcomes.

