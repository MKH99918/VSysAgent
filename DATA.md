# Data and protocols

## Archived evidence

data/outcomes.csv has 4,600 rows across 30 configurations, not 4,600 independent tasks.
run is the key into data/manifest.json. task_id is matched within a benchmark.
passed is the final binary class outcome. public_passed is defined in this file only for local
ClassEval-TDD runs. route records full_sysml or no_sysml for the adaptive
workflow; blanks do not encode a decision. The manifest records the SHA-256 of
each original result file for provenance. Those original files contain test code
and model responses and are not distributed here.

ClassEval and ClassEval-Pro use the same tests for feedback and scoring.
Remote ClassEval-TDD runs use the private suite for both. Local ClassEval-TDD
uses public tests for repair and stopping, then private method and class tests
for final scoring. Direct, Full and Cascaded passed 41, 50 and 47 public suites, respectively.
Their private pass counts were 32, 38 and 38 out of 100.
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
weight to datasets. All differences are computed before rounding. Archived Full ablations (reports/table5.csv)
uses variant minus full. The first two columns of reports/paired.csv identify
the full and comparison settings. The four following counts partition all
paired tasks. Exact two-sided McNemar p-values use the discordant pairs and
are unadjusted. reports/local_tdd.csv separates public and private outcomes.


## Cascaded comparisons and ablations

In data/cascaded_outcomes.csv the primary key is (model, dataset, mode, task_id).
The model tags local, qwen38, deepseekv41 and kimi25 follow the order in the
README results table. Pair no_sysml (Direct) and cascaded by task within model
and benchmark. Additional Qwen3.8-Flash ClassEval modes are wo_compaction,
wo_gate2, wo_local_ast, tier2_full and tier2_wo_sysml. The R1–R2 row of Table 8
uses Default Light truncated before terminal diagram calls. No third-round pass
was recorded in that run. The Tier-2 variants were separate runs and reached
round three on different subsets.

passed is the final scoring outcome. For local ClassEval-TDD, public_passed and
pass_round refer to the development suite. A zero pass_round indicates no
recorded development pass. rounds counts coding rounds. escalated records
modeling escalation. route is the terminal route label. model_tokens counts
diagram tokens included in total_tokens. Empty fields mean unavailable.
For local ClassEval-Pro Direct, only the archived pass indicators and aggregate
cost are available. The Direct pass indicators are reused from data/outcomes.csv.
The aggregate cost comes from reports/pareto_local_all3.csv. No per-task
costs have been imputed. This export excludes prompts, source solutions,
test suites, generated programs, tracebacks and provider response bodies.

## Controlled ClassEval-TDD study (IST Study 1)

`run_controlled_tdd.py` (Stage 1: public-test-only draft generation, offline C vs. D target-divergence diagnostics, and repair arms B, D, E, and F) and `score_controlled_tdd.py` (Stage 2: independent one-shot private-test scoring with `draft_sha256` parity verification) are separated to prevent private-test leakage. Summary and paired statistical tables (exact two-sided McNemar *p*-values and 10,000-resample paired percentile bootstrap 95% CIs) are exported to:

- `reports/controlled_tdd_local_summary.csv` and `reports/controlled_tdd_local_paired.csv` (local `qwen2.5-coder:7b`)
- `reports/controlled_tdd_qwen38_summary.csv` and `reports/controlled_tdd_qwen38_paired.csv` (cloud `qwen3.8-flash`)

Raw per-class JSON outputs in `runs/controlled_tdd/` may contain benchmark test code and model responses and are excluded from Git tracking via `.gitignore`.

SHA256SUMS lists the release files using their archived bytes. Line-ending
conversion can change a checksum. The manifest input hashes refer to the
separate upstream files required for live inference.
