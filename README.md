# When Does Method-Level Repair Help? Selective Repair for LLM-Based Class Generation

Research software and experimental data for a manuscript prepared for *Information and Software Technology* (IST, Elsevier).

Baokun Hu, Kehao Mao, Ruixing Lin, Dibin Zhou, Zhihua Li, Guanyu Lu and Zewen Li<br>
School of Information Science and Technology, Hangzhou Normal University, China<br>
Correspondence: Baokun Hu (Bourne@hznu.edu.cn)

This repository implements a two-stage selective repair workflow for LLM-based
class-level code generation. Stage 1 generates a compact shared draft (`Group A`),
cleans unittest diagnostics, builds an AST call and shared-attribute dependency
graph, applies surgical method-level AST splicing with fixed-rule whole-class
fallback (`Group D`), and enforces a monotonic public-test guard. Stage 2
(`score_controlled_tdd.py`) verifies `draft_sha256` parity and scores frozen
candidates once on held-out private tests. The repository also retains archived
workflow-level **Cascaded** evaluations across four LLMs and three public
benchmarks.

## Verify the archived results offline

Use Python 3.10 or later from the repository root. Both commands use only the
standard library. They require no model, service credentials or benchmark downloads
and never execute generated programs.

```bash
python reproduce.py
python verify_cascaded.py
```

The first command rebuilds six CSV reports from 4,600 archived outcomes in 30
configurations. The second checks 2,000 paired comparisons and the ClassEval
ablations against the supplied reports. The 4,500 rows in
[data/cascaded_outcomes.csv](data/cascaded_outcomes.csv) comprise 4,000 paired
run records plus 500 ablation records. These counts include repeated uses of the
same tasks. The local ClassEval-Pro Direct run has only an aggregate token count
(659,365). The verification script reads that value from the archived summary.

| IST manuscript | Repository files | Scope |
|---|---|---|
| Table 1 | `cascaded_engine.py`, `run_controlled_tdd.py`, `settings.ini` | Fixed pipeline parameters and soft budget threshold |
| Table 2 | [controlled_tdd_local_summary.csv](reports/controlled_tdd_local_summary.csv), [controlled_tdd_qwen38_summary.csv](reports/controlled_tdd_qwen38_summary.csv) | Study 1: Held-out private-test outcomes (A/B/D/E/F) |
| Table 3 | [controlled_tdd_local_paired.csv](reports/controlled_tdd_local_paired.csv), [controlled_tdd_qwen38_paired.csv](reports/controlled_tdd_qwen38_paired.csv) | Study 1: Paired bootstrap 95% CIs and exact McNemar tests |
| Table 4 | `run_controlled_tdd.py`, `score_controlled_tdd.py` | Study 1: Exhaustive failing-method strata and C vs. D divergence |
| Table 5 | [pareto_master_4models.csv](reports/pareto_master_4models.csv) | Study 2: 2,000 paired cascaded runs (4 LLMs x 3 benchmarks) |
| Table 6 | [ablation_ch4_qwen38_classeval.csv](reports/ablation_ch4_qwen38_classeval.csv) | Study 3: Strategy trade-offs on ClassEval (Qwen3.8-Flash) |
| Legacy archive | [table2.csv](reports/table2.csv)--[table5.csv](reports/table5.csv), [paired.csv](reports/paired.csv), [local_tdd.csv](reports/local_tdd.csv) | Retained offline verification archive |

The filenames and manifest IDs preserve the original experiment numbering.
See [DATA.md](DATA.md) for field definitions, test access and source datasets.

## Controlled ClassEval-TDD study (Study 1, held-out private tests)

| Model | A (Draft) | B (Whole-Class) | D (Method-First AST) | E (Text Plan) | F (Dual SysML) | D vs. B Tokens |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-Coder-7B (Local) | 31% (95.0k) | 35% (251.0k) | **40% (189.6k)** | 35% (342.9k) | 34% (351.7k) | **-24.45% (-39.35% repair)** |
| Qwen3.8-Flash (Cloud) | 47% (112.4k) | 56% (234.5k) | **54% (188.8k)** | 53% (293.2k) | 54% (317.4k) | **-19.50% (-37.46% repair)** |

All arms start from identical SHA-256-verified Group A drafts, use only public tests
during repair under a 3,600-token pre-call continuation threshold (max 2 repair rounds),
and are scored once on unseen private method and class tests. Neither B nor D caused
any observed private regression relative to A (E had 1 regression on each model).

## Cascaded versus single-pass generation (Study 2)

| Model | Direct | Cascaded | Change (pp) | Total token reduction |
|---|---:|---:|---:|---:|
| Qwen2.5-Coder-7B | 28.78% | 34.56% | +5.78 | 4.59% |
| Qwen3.8-Flash | 46.44% | 57.11% | +10.67 | 15.25% |
| DeepSeek-V4.1-Flash | 55.33% | 63.78% | +8.44 | 2.45% |
| Kimi K2.5 | 46.89% | 57.56% | +10.67 | 8.65% |

Pass rates give each benchmark equal weight. Token totals pool 500 instances per
model. Nine of the twelve model–benchmark comparisons improved on both measures.
Only local ClassEval-TDD used separate public tests for repair and private tests
for scoring. Other results measure success on tests available during repair.
Full and Cascaded comparisons use separate baseline runs.

## Credential handling

Cloud inference reads `VSYS_API_KEY` and `VSYS_BASE_URL` at runtime. Supply them
only to the inference process through a trusted secret manager or a temporary
environment. Use a trusted HTTPS endpoint with no key in the URL. HTTP is
accepted only on loopback. Local Ollama uses a non-secret SDK placeholder.
Keep credentials out of configuration files, notebooks, command arguments,
Git history and issue reports.

The three benchmark adapters pass a minimal environment to child processes.
This limits accidental credential inheritance. Generated programs still run
under the caller's OS permissions. For untrusted code, use an isolated disposable
environment without personal files, host credentials or unrestricted networking.
Keep the real provider key outside that environment behind a restricted proxy.
Raw run files may contain test code and model responses. Keep them private.

With the client dependencies installed, run `python test_isolation.py` for
offline checks using synthetic credentials and a simulated provider error.

## Run a new experiment

These commands require a separate environment. The machine used for packaging ran
Python 3.13.5 on Windows. The SDK version in requirements.txt records this environment.
Install the dependencies required by the selected benchmark separately. Changes
in the environment or model service can affect pass rates even at temperature zero.

1. Use an isolated, disposable environment for new generation runs. Candidates are
   untrusted Python programs. A subprocess and a timeout do not provide a security
   boundary. Keep personal files and credentials out of reach of candidate code.
   For remote inference use a restricted external proxy with a disposable token.
2. Install the client with `python -m pip install -r requirements.txt`.
3. Obtain the three inputs following DATA.md. Run `python experiment.py --check`.
4. Run `python experiment.py` to list the 30 archived configuration IDs. Specifying an ID alone
   prints its command without invoking any service.
5. For remote runs, set VSYS_BASE_URL and VSYS_API_KEY in the environment for
   the appropriate OpenAI-compatible endpoint. Confirm the provider accepts the
   model name in data/manifest.json. Remote calls may incur charges.
   For local runs, serve qwen2.5-coder:7b with Ollama at 127.0.0.1:11434.

```text
python experiment.py qwen38-classeval-adaptive
python experiment.py qwen38-classeval-adaptive --execute
python experiment.py local-classevaltdd-no_sysml --execute
python experiment.py local-classevaltdd-adaptive --execute
```

Run one configuration at a time. New outputs go to runs/. Archive a previous
output before repeating it. The local TDD final results end in _scored.csv.
The offline analysis always reads the frozen outcomes, never new run files.
The three run_classeval scripts implement the dataset adapters. run_local.py
sets up Ollama and the local scoring protocol. run_classeval_baselines.py
and run_ablation.py implement the additional comparisons. The three prompt
templates are in prompts/. Model requests are sequential.

## Controlled ClassEval-TDD runs (Stage 1 / Stage 2 separated)

```bash
# Stage 1 (public tests only; zero private-test access)
python run_controlled_tdd.py --model qwen38 --stage draft
python run_controlled_tdd.py --model qwen38 --stage diagnose
python run_controlled_tdd.py --model qwen38 --stage repair --groups B,D,E,F

# Stage 2 (verify draft_sha256 parity and score frozen code once on private tests)
python score_controlled_tdd.py --model qwen38
```

Use `--model local` for local Ollama (`qwen2.5-coder:7b`).

## Cascaded runs

After preparing the benchmark files, run these commands in a fresh, isolated
working copy. The first uses a remote endpoint and can incur charges. The second
uses a local Ollama service. Both execute generated code.

```bash
python run_classeval.py --model qwen3.8-flash --ablation cascaded --tag qwen38
python run_local.py classevaltdd cascaded
```

See `python run_cascaded_ablation.py --help` for the variant names. Archive the effective
settings with every new run. The supplied default settings and historical
Tier-2 configurations differ. Use the frozen reports for the paper comparisons.

## Interactive visualization UI

[app.py](app.py) provides a Streamlit interface (currently in Chinese) with two tabs:

1. **White-box generation and verification pipeline** — step through SysML diagram
   generation, complexity routing, code synthesis, unit testing and cascaded repair
   for a task from ClassEval, ClassEval-TDD or ClassEval-Pro (once downloaded per
   [DATA.md](DATA.md)), or for a custom class skeleton. The sidebar supports local
   Ollama (`qwen2.5-coder:7b`) and OpenAI-compatible cloud presets (Qwen3.8-Flash,
   DeepSeek-V4.1-Flash, Kimi K2.5, or a custom endpoint), reading `VSYS_BASE_URL`
   and `VSYS_API_KEY` as defaults when set.
2. **Pareto and ablation dashboard** — visualizes the archived CSVs in `reports/`
   (`pareto_master_4models.csv`, `ablation_ch4_qwen38_classeval.csv` and
   `table3.csv`) without requiring a model endpoint or benchmark downloads.

Install the UI dependencies via [requirements-ui.txt](requirements-ui.txt) and
launch from the repository root:

```bash
python -m pip install -r requirements-ui.txt
streamlit run app.py
```

Running unit tests in the UI executes generated Python code under the caller's OS
permissions, so use an isolated environment for untrusted runs. PlantUML diagram
previews encode the diagram source into a request URL for
`https://www.plantuml.com/plantuml/svg/`.

## Repository layout

```text
.
├── app.py                        # Streamlit interactive UI and experiment dashboard
├── cascaded_engine.py            # Selective AST repair engine (dependency graph, splicing, guard)
├── run_controlled_tdd.py         # Stage 1 controlled ClassEval-TDD runner (public tests only)
├── score_controlled_tdd.py       # Stage 2 independent private-test scorer (draft_sha256 verified)
├── generate_feedback.py          # SysML/UML diagram generation and helper utilities
├── utils.py                      # OpenAI-compatible client, config and completion helpers
├── execution_env.py              # Minimal subprocess environment helper
├── settings.ini                  # Default evaluation, routing and cascaded parameters
├── prompts/                      # SysML activity, state machine and code prompt templates
├── reproduce.py                  # Offline rebuild of legacy archived CSV reports
├── verify_cascaded.py            # Offline verification of Cascaded and ablation reports
├── analyze_pareto.py             # Pareto summary report generator
├── experiment.py                 # Manifest-driven experiment launcher
├── run_classeval*.py             # ClassEval, ClassEval-TDD, ClassEval-Pro and baseline runners
├── run_local.py                  # Local Ollama runner and TDD scoring protocol
├── run_ablation.py               # Legacy workflow ablation runner
├── run_cascaded_ablation.py      # Cascaded ablation runner
├── test_isolation.py             # Offline credential and environment isolation tests
├── paper_ist/                    # IST manuscript source, bibliography, and SVG/PDF figure generator
├── data/                         # Archived outcomes (outcomes.csv, cascaded_outcomes.csv) & manifest.json
├── reports/                      # CSV summary tables referenced in the manuscript and UI
├── requirements.txt              # Core inference client dependency
├── requirements-ui.txt           # Optional Streamlit visualization UI dependencies
├── DATA.md                       # Field definitions, protocols and upstream dataset links
├── CITATION.cff                  # Machine-readable citation metadata
├── LICENSE                       # MIT License for repository source code
└── SHA256SUMS                    # Archived release checksums
```

## Attribution and license

The original implementation credits StructGen as a starting point. Repository
source code is released under the [MIT License](LICENSE). Third-party benchmark
inputs remain subject to their respective licenses and terms.

## Citation

If you use VSysAgent or this replication package in your work, please cite the
accompanying manuscript using the metadata in [CITATION.cff](CITATION.cff).

