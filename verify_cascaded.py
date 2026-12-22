"""Check the JSS Cascaded results offline using only numeric and categorical data."""
from pathlib import Path
import csv
from collections import defaultdict
from reproduce import exact, check

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    groups = defaultdict(dict)
    for row in read("data/cascaded_outcomes.csv"):
        key = row["model"], row["dataset"], row["mode"]
        task = row["task_id"]
        check(task not in groups[key] and row["passed"] in {"0", "1"}, (key, task))
        groups[key][task] = row
    check(len(groups) == 29, "Expected 24 comparison runs and 5 ablations")
    refs = read("reports/pareto_master_4models.csv")
    models = ["local", "qwen38", "deepseekv41", "kimi25"]
    datasets = ["classeval", "classevaltdd", "classevalpro"]
    total = repaired = local = escalated = 0
    for i, model in enumerate(models):
        tokens = [0, 0]
        rates = [0.0, 0.0]
        for j, dataset in enumerate(datasets):
            ref = refs[4*i+j]
            a, b = (groups[model, dataset, mode] for mode in ("no_sysml", "cascaded"))
            check(a.keys() == b.keys() and len(a) == int(ref["N"]), (model, dataset))
            total += len(a)
            for k, (run, label) in enumerate([(a, "direct"), (b, "cascaded")]):
                n = sum(int(x["passed"]) for x in run.values())
                check(n == int(ref[label+"_pass"]), (model, dataset, label))
                rates[k] += 100*n/len(a)/3
                if (model, dataset, k) == ("local", "classevalpro", 0):
                    # Only the aggregate Direct cost survives for this run.
                    cost = int(read("reports/pareto_local_all3.csv")[2]["direct_tokens"])
                else:
                    cost = sum(int(x["total_tokens"]) for x in run.values())
                check(cost == int(ref[label+"_tokens"]), (model, dataset, cost))
                tokens[k] += cost
            wins = sum(b[t]["passed"] > a[t]["passed"] for t in a)
            losses = sum(b[t]["passed"] < a[t]["passed"] for t in a)
            check(abs(exact(wins, losses)-float(ref["mcnemar_p"])) < 0.00000051, ref)
            if model != "local":
                for x in b.values():
                    repaired += x["pass_round"] == "2"
                    local += x["pass_round"] == "2" and x["route"] == "local_repair"
                    escalated += x["escalated"] == "1"
        ref = refs[4*i+3]
        for k, label in enumerate(["direct", "cascaded"]):
            check(tokens[k] == int(ref[label+"_tokens"]), ref)
            check(round(rates[k], 2) == float(ref[label+"_pct"]), ref)
        gain = rates[1]-rates[0]
        saved = 100*(1-tokens[1]/tokens[0])
        check(round(gain, 2) == float(ref["gain_pp"]), ref)
        check(round(saved, 2) == float(ref["token_saved_pct"]), ref)
        print(f"{model}: {gain:+.2f} pp, {saved:.2f}% fewer tokens")
    print(f"{total} pairs. Cloud round 2: {repaired} new passes, {local} local. Escalations: {escalated}.")
    variants = ["no_sysml", "cascaded", "cascaded", "wo_gate2", "wo_local_ast",
                "wo_compaction", "tier2_wo_sysml", "tier2_full"]
    refs = read("reports/ablation_ch4_qwen38_classeval.csv")
    check(len(refs) == len(variants), "Unexpected ablation table")
    for i, mode in enumerate(variants):
        rows = groups["qwen38", "classeval", mode]
        check(len(rows) == 100, mode)
        passed = sum(int(x["passed"]) for x in rows.values())
        cost = sum(int(x["total_tokens"]) for x in rows.values())
        if i == 2:
            # R1-R2 is a truncation of Default Light, with no new round-3 passes.
            check(all(x["pass_round"] != "3" for x in rows.values()), mode)
            cost -= sum(int(x["model_tokens"]) for x in rows.values())
        check((passed, cost) == (int(refs[i]["passed"]), int(refs[i]["total_tokens"])), mode)
    print("Verified pass counts and total tokens for all eight Table 8 rows.")


if __name__ == "__main__":
    main()
