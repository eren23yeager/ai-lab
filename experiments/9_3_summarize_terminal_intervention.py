"""Audit the list mechanism runs and report paired follow and context effects."""
import json
from pathlib import Path

import numpy as np

from stage_6_1_list_programs import make_list_data
from stage_9_2_terminal_intervention import CONDITIONS, SPLIT, fingerprint, pair_plan


ROOT = Path("runs/terminal_mechanism")
SWITCHES = {
    "recipient_context_change": ("gold_recipient", "replace_context"),
    "donor_context_change": ("gold_donor", "transplant_prefix"),
}
CASES = {
    602: (0, "list_domain", "11e3e573-d028-41f7-5f02-5d655db5971a"),
    848: (3, "coverage_recheck", "ed99edec-59db-f094-1d4e-cb4f654f0880"),
}


def load_run(seed, width, offset, gpu, original, arm, plan, historical):
    base = ROOT / f"qwen_process_{width}_{seed}"
    assert base.with_suffix(".exit").read_text().strip() == "0"
    assert base.with_suffix(".log").read_text().splitlines()[-1].startswith(f"done {seed} diffuse process ")
    run = json.loads(base.with_suffix(".json").read_text())
    data, tests, metadata = arm
    old = json.loads(Path(f"runs/{original}/{base.name}.json").read_text())
    assert run["dataset"] == old["dataset"] == metadata
    assert all(run[key] == value for key, value in historical["budget"].items())
    assert run["torch"] == old["torch"] and run["gpu_uuid"] == gpu
    assert run["list_program_offset"] == offset and run["order_seed"] == 43600 + seed
    assert run["supervision"] == "process" and run["support"] == "diffuse"
    assert run["ordered_training_rows_sha256"] == fingerprint(data["diffuse"]) == (
        historical["training_rows_sha256"][str(width)]
    )
    assert run["ordered_test_rows_sha256"] == {k: fingerprint(rows) for k, rows in tests.items()}
    assert run["ordered_test_rows_sha256"][SPLIT] == historical["ordered_test_rows_sha256"]
    assert list(run["metrics"]) == list(run["state_repairs"]) == ["1", "4"]
    n = len(plan["pairs"])
    intervention = run["terminal_intervention"]
    assert all(intervention[key] == value for key, value in plan.items())
    assert intervention["evaluation_rows"] == n * len(CONDITIONS)
    assert intervention["tokens_per_prediction"] == 6
    predictions = intervention["predictions"]
    assert list(predictions) == list(CONDITIONS)
    assert all(len(values) == n and all(len(value) == 6 for value in values) for values in predictions.values())
    drift = {}
    for epoch in ("1", "4"):
        assert run["metrics"][epoch].keys() == old["metrics"][epoch].keys() == tests.keys()
        current = {name: v["correct_final"] for name, v in run["metrics"][epoch].items()}
        before = {name: v["correct_final"] for name, v in old["metrics"][epoch].items()}
        for cond in ("native", "second", "both", "first"):
            current[cond] = run["state_repairs"][epoch]["final"][cond]
            before[cond] = old["state_repairs"][epoch]["final"][cond]
        drift[epoch] = {k: sum(a != b for a, b in zip(values, before[k], strict=True))
                        for k, values in current.items()}
    return predictions, drift


def summarize(seed, rows, plan, predictions):
    pairs = plan["pairs"]
    n = len(pairs)
    programs = [rows[pair["recipient_index"]][1] for pair in pairs]
    program_masks = {";".join(p): np.array([ops == p for ops in programs])
                     for p in dict.fromkeys(programs)}
    last = np.array([p[-1] for p in programs])
    op_masks = {op: last == op for op in sorted(set(last))}
    expected = np.array([p["terminal_outputs"] for p in pairs])
    expected = np.char.ljust(expected, 6, "~")
    outcomes = {width: {name: np.asarray(v) for name, v in values.items()} for width, values in predictions.items()}
    follow = {width: {name: values[name] == expected[:, second]
                      for name, (_, _, second) in CONDITIONS.items()} for width, values in outcomes.items()}
    context_correct = {width: {name: values[name] == expected[:, context]
                               for name, (context, _, _) in CONDITIONS.items()}
                       for width, values in outcomes.items()}
    signals = {width: {f"{name}_follow": score.astype(int) for name, score in follow[width].items()}
               for width in predictions}
    for width in predictions:
        signals[width]["first_state_coherence_follow_change"] = (
            follow[width]["transplant_prefix"].astype(int) - follow[width]["replace_second"]
        )
        for name, (context, _, second) in CONDITIONS.items():
            if context != second:
                signals[width][f"{name}_context_answer"] = context_correct[width][name].astype(int)
        for name, (gold, changed) in SWITCHES.items():
            signals[width][f"{name}_follow_change"] = follow[width][changed].astype(int) - follow[width][gold]
            signals[width][f"{name}_answer_flip"] = (outcomes[width][gold] != outcomes[width][changed]).astype(int)
            signals[width][f"{name}_switch_to_context_answer"] = (
                follow[width][gold] & context_correct[width][changed]
            ).astype(int)

    def metrics(mask):
        return {name: {"narrow_pct": 100 * float(a[mask].mean()),
                       "wide_pct": 100 * float(signals[12][name][mask].mean()),
                       "wide_minus_narrow_pp": 100 * float((signals[12][name] - a)[mask].mean())}
                for name, a in signals[6].items()}

    groups = np.stack(list(program_masks.values()))
    draws = np.random.default_rng(96300 + seed).integers(len(groups), size=(10000, len(groups)))
    denominator = groups.sum(axis=1)[draws].sum(axis=1)
    intervals = {name: np.percentile(100 * (groups @ (signals[12][name] - a))[draws].sum(axis=1)
                                      / denominator, [2.5, 97.5]).tolist() for name, a in signals[6].items()}
    counterexamples = {}
    for name, (context, first, second) in CONDITIONS.items():
        if context == second:
            continue
        for width in predictions:
            cases = {
                "context_answer": context_correct[width][name],
                "different_answer": ~context_correct[width][name] & ~follow[width][name],
            }
            gold = "gold_recipient" if second == 0 else "gold_donor"
            for label, mask in cases.items():
                selected = np.flatnonzero(follow[width][gold] & mask)[:5]
                counterexamples[f"{name}/{width}/{label}"] = [
                    {**pairs[i], "program": programs[i], "input": rows[pairs[i][
                        "recipient_index" if context == 0 else "donor_index"]][0],
                     "first_state_source": first, "raw_prediction": predictions[width][name][i],
                     "raw_gold_control_prediction": predictions[width][gold][i]} for i in selected
                ]
    return {"rows": n, "all": metrics(np.ones(n, dtype=bool)), "program_bootstrap_95pct": intervals,
            "by_program": {name: {"rows": int(m.sum()), "metrics": metrics(m)} for name, m in program_masks.items()},
            "by_terminal_operator": {name: {"rows": int(m.sum()), "metrics": metrics(m)} for name, m in op_masks.items()},
            "counterexamples": counterexamples}


def main():
    audit = json.loads((ROOT / "9_1_terminal_audit.json").read_text())
    report = {}
    for seed, (offset, original, gpu) in CASES.items():
        arms = {w: make_list_data(seed, w, offset) for w in (6, 12)}
        rows = arms[6][1][SPLIT]
        assert arms[6][1] == arms[12][1]
        plan = pair_plan(rows, arms[6][0]["diffuse"], arms[12][0]["diffuse"], seed, True)
        predictions, differences = {}, {}
        for w, arm in arms.items():
            predictions[w], differences[w] = load_run(seed, w, offset, gpu, original, arm, plan, audit[str(seed)])
        report[seed] = {"pair_sha256": plan["pair_sha256"], "baseline_correctness_disagreements": differences,
                        **summarize(seed, rows, plan, predictions)}
        print(seed, report[seed]["rows"], report[seed]["all"]["replace_second_follow"], flush=True)
    (ROOT / "9_3_terminal_intervention.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
