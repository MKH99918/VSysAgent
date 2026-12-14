# VSysAgent: An Adaptive Multi-Agent Framework for Class-Level Code Generation with V-Model-Guided Design and Iterative Repair

Cluster Computing | Online Resource 1 | Replication package

Baokun Hu, Kehao Mao, Ruixing Lin, Guanyu Lu, Zewen Li
School of Information Science and Technology, Hangzhou Normal University, Hangzhou, China
Correspondence: Baokun Hu (Bourne@hznu.edu.cn)

## Verify the paper without an API key

From this directory, run `python reproduce.py` with Python 3.10 or later.
This offline analysis uses only the standard library. It checks the completeness of
30 configurations and matches task identifiers within each dataset before writing
the results to `reports/`. It does not execute generated code.

| Paper | Output | Scope |
|---|---|---|
| Table 1 | generate_feedback.py, settings.ini | Structural feature weights and routing rule |
| Table 2 | reports/table2.csv | Three remote models on all three benchmarks |
| Table 3 | reports/table3.csv | Qwen3.8-Flash on ClassEval, including Reflexion |
| Table 4 | reports/table4.csv | Local Qwen2.5-Coder-7B, final scores |
| Table 5 | reports/table5.csv | Qwen3.8-Flash on ClassEval, paired variants |

The macro-average gains in percentage points are 22.89 (DeepSeek-Flash),
31.89 (Qwen3.8-Flash), 30.44 (Kimi K2.5) and 9.67 (local Qwen2.5-Coder-7B).
See [DATA.md](DATA.md) for the test access rules, external inputs and field definitions.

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
4. Run `python experiment.py` to list all run IDs. Specifying an ID alone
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

## Attribution

The original implementation credits StructGen as a starting point. Third-party
benchmark inputs remain subject to their respective terms. This research
package does not grant a separate software or data license.

