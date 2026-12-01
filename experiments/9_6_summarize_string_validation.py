"""Audit and summarize independently trained string mechanism pairs by split and order."""
import json
from importlib import import_module
from pathlib import Path

import numpy as np

from stage_5_1_coupled_strings import make_coupled_data
from stage_9_2_terminal_intervention import CONDITIONS, SPLIT, coverage, fingerprint, pair_plan


ROOT = Path("runs/string_validation")
PREFLIGHT = Path("runs/terminal_mechanism/9_5_string_preflight.json")
GPUS = {1008: "11e3e573-d028-41f7-5f02-5d655db5971a", 1017: "ed99edec-59db-f094-1d4e-cb4f654f0880"}


def summarize_order(seed, order_seed, reference, arms, plan):
    runs = {}
    for width, (training, tests, metadata) in arms.items():
        base = ROOT / f"qwen_process_{width}_{seed}_{order_seed}"
        assert base.with_suffix(".exit").read_text().strip() == "0"
        assert base.with_suffix(".log").read_text().splitlines()[-1].startswith(f"done {seed} diffuse process ")
        run = json.loads(base.with_suffix(".json").read_text())
        assert run["dataset"] == json.loads(json.dumps(metadata))
        assert run["ordered_training_rows_sha256"] == fingerprint(training["diffuse"]) == (
            reference["training_sha256"][str(width)]
        )
        assert run["ordered_test_rows_sha256"] == {key: fingerprint(rows) for key, rows in tests.items()} == (
            reference["ordered_test_sha256"]
        )
        assert run["order_seed"] == order_seed and run["gpu_uuid"] == GPUS[seed]
        assert run["model"] == ".cache/qwen3_06b" and run["support"] == "diffuse" and run["supervision"] == "process"
        assert run["updates"] == 1836 and run["epochs"] == 4 and run["batch_size"] == 32
        assert all(run[k] == v for k, v in reference["budget"].items() if k != "updates_per_epoch")
        assert list(run["state_repairs"]) == list(run["metrics"]) == ["1", "4"]
        for epoch in ("1", "4"):
            assert run["metrics"][epoch].keys() == tests.keys()
            assert all(len(values["correct_final"]) == len(tests[key])
                       for key, values in run["metrics"][epoch].items())
        inter = run["terminal_intervention"]
        assert all(inter[k] == v for k, v in plan.items())
        assert inter["pair_sha256"] == reference["pair_sha256"]
        assert inter["evaluation_rows"] == reference["terminal_decodes_per_arm"]
        assert inter["tokens_per_prediction"] == 6 and inter["predictions"].keys() == CONDITIONS.keys()
        assert all(len(values) == reference["intervention_pairs"] and all(len(v) == 6 for v in values)
                   for values in inter["predictions"].values())
        runs[width] = run

    assert all(runs[6][key] == runs[12][key] for key in coverage.previous.BUDGET)
    rows = arms[6][1][SPLIT]
    n_inputs = len(reference["holdout"])
    seen = set.union(*(coverage.observed_transitions(arm[0]["diffuse"]) for arm in arms.values()))
    neither = np.asarray([(ops[-1], states[1]) not in seen for _, ops, states in rows])
    n_programs = len(rows) // n_inputs
    draws = np.random.default_rng(96300 + seed).integers(n_programs, size=(10000, n_programs))
    repairs = {}
    for epoch in ("1", "4"):
        repairs[epoch] = {}
        for name in ("native", "second", "both"):
            scores = [np.asarray(runs[w]["state_repairs"][epoch]["final"][name], dtype=bool) for w in (6, 12)]
            assert len(scores[0]) == len(scores[1]) == len(rows)
            gap = 100 * (scores[1].astype(int) - scores[0])
            repairs[epoch][name] = {
                "narrow_wide_pct": [100 * float(v.mean()) for v in scores],
                "gap_pp": float(gap.mean()), "neither_rows": int(neither.sum()),
                "neither_gap_pp": float(gap[neither].mean()),
                "program_bootstrap_95pct": np.percentile(gap.reshape(-1, n_inputs).mean(axis=1)[draws].mean(axis=1),
                                                         [2.5, 97.5]).tolist(),
            }
    predictions = {w: run["terminal_intervention"]["predictions"] for w, run in runs.items()}
    intervention = import_module("9_3_summarize_terminal_intervention").summarize(seed, rows, plan, predictions)
    return {"repairs": repairs, "terminal_intervention": intervention}


def main():
    preflight = json.loads(PREFLIGHT.read_text())["splits"]
    result = {}
    for split, reference in preflight.items():
        seed = int(split)
        arms = {w: make_coupled_data(seed, w) for w in (6, 12)}
        assert arms[6][1] == arms[12][1]
        rows = arms[6][1][SPLIT]
        plan = pair_plan(rows, arms[6][0]["diffuse"], arms[12][0]["diffuse"], seed, False)
        result[split] = {}
        for order_seed in (43600 + seed, 53600 + seed):
            values = summarize_order(seed, order_seed, reference, arms, plan)
            result[split][order_seed] = values
            print(split, order_seed, values["terminal_intervention"]["all"]["replace_second_follow"], flush=True)
    (ROOT / "9_6_string_validation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
