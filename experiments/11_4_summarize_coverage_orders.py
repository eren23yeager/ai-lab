"""Audit list coverage pairs and report the repair contrast by training order."""
import json
from importlib import import_module
from pathlib import Path

from stage_6_1_list_programs import make_list_data
from stage_9_2_terminal_intervention import CONDITIONS, SPLIT, coverage, fingerprint, pair_plan


ROOT = Path("runs/coverage_orders")
CASES = {
    602: (0, "8_1_existing_reanalysis", "11e3e573-d028-41f7-5f02-5d655db5971a"),
    848: (3, "8_1_new_coverage", "ed99edec-59db-f094-1d4e-cb4f654f0880"),
}


def audit_run(base, split, order, offset, gpu, arm, reference, plan):
    assert base.with_suffix(".exit").read_text().strip() == "0"
    assert base.with_suffix(".log").read_text().splitlines()[-1].startswith(f"done {split} diffuse process ")
    run = json.loads(base.with_suffix(".json").read_text())
    training, tests, metadata = arm
    assert run["order_seed"] == order and run["list_program_offset"] == offset and run["gpu_uuid"] == gpu
    assert run["dataset"] == metadata and run["support"] == "diffuse" and run["supervision"] == "process"
    assert all(run[key] == value for key, value in reference["budget"].items())
    assert run["ordered_training_rows_sha256"] == fingerprint(training["diffuse"]) == (
        reference["training_rows_sha256"][str(metadata["train_orbits"])]
    )
    assert run["ordered_test_rows_sha256"] == {k: fingerprint(v) for k, v in tests.items()}
    assert run["ordered_test_rows_sha256"][SPLIT] == reference["ordered_test_rows_sha256"]
    assert list(run["metrics"]) == list(run["state_repairs"]) == ["1", "4"]
    for epoch in ("1", "4"):
        assert run["metrics"][epoch].keys() == tests.keys()
        assert all(len(v["correct_final"]) == len(tests[k]) for k, v in run["metrics"][epoch].items())
        assert all(len(v) == len(tests[SPLIT]) for v in run["state_repairs"][epoch]["final"].values())
    terminal = run["terminal_intervention"]
    assert all(terminal[key] == value for key, value in plan.items())
    assert terminal["evaluation_rows"] == len(plan["pairs"]) * len(CONDITIONS) and terminal["tokens_per_prediction"] == 6
    predictions = terminal["predictions"]
    assert predictions.keys() == CONDITIONS.keys()
    assert all(len(v) == len(plan["pairs"]) and all(len(x) == 6 for x in v) for v in predictions.values())
    return run


def main():
    result = {}
    changes = {}
    mechanism = import_module("9_3_summarize_terminal_intervention").summarize
    for split, (offset, source, gpu) in CASES.items():
        reference = json.loads((coverage.ROOT / f"{source}.json").read_text())[str(split)]
        arms = {width: make_list_data(split, width, offset) for width in (6, 12)}
        assert arms[6][1] == arms[12][1]
        rows = arms[6][1][SPLIT]
        plan = pair_plan(rows, arms[6][0]["diffuse"], arms[12][0]["diffuse"], split, True)
        original = json.loads(Path(f"runs/terminal_mechanism/qwen_process_6_{split}.json").read_text())
        assert original["terminal_intervention"]["pair_sha256"] == plan["pair_sha256"]
        result[split] = {"original_order": 43600 + split, "original_checkpoints": reference["checkpoints"],
                         "new_orders": {}}
        changes[split] = []
        for order in (53600 + split, 63600 + split):
            directory = ROOT / str(order)
            runs = {w: audit_run(directory / f"qwen_process_{w}_{split}", split, order, offset, gpu, arm, reference, plan)
                    for w, arm in arms.items()}
            report = coverage.summarize(split, offset, directory)
            predictions = {w: run["terminal_intervention"]["predictions"] for w, run in runs.items()}
            report["terminal_intervention"] = mechanism(split, rows, plan, predictions)
            report["seen_training_input_pct"] = {ep: {w: 100 * r["metrics"][ep]["seen_training_input"]["state_accuracy"][-1]
                                                    for w, r in runs.items()} for ep in ("1", "4")}
            result[split]["new_orders"][order] = report
            reduction = report["checkpoints"]["4"]["all"]["gap_reduction_pp"]
            changes[split].append(reduction)
            print(split, order, "second-state repair gap reduction pp", round(reduction, 3), flush=True)

    positive = sum(delta > 0 for values in changes.values() for delta in values)
    means = {split: sum(values) / len(values) for split, values in changes.items()}
    decision = {"positive_new_pairs": positive, "split_mean_reduction_pp": means,
                "prediction_met": positive >= 3 and all(value > 0 for value in means.values())}
    (ROOT / "11_4_coverage_orders.json").write_text(json.dumps({"splits": result, "decision": decision}, indent=2) + "\n")
    print(decision, flush=True)


if __name__ == "__main__":
    main()
