"""Audit the fixed-budget extension and track suffix omissions through training."""
import json
from importlib import import_module
from pathlib import Path

import numpy as np

from stage_5_1_coupled_strings import make_coupled_data
from stage_9_2_terminal_intervention import CONDITIONS, SPLIT, coverage, fingerprint, pair_plan


ROOT = Path("runs/string_extension")
ORIGINAL = Path("runs/string_validation")
PREFLIGHT = Path("runs/terminal_mechanism/9_5_string_preflight.json")
SEED, ORDER_SEED = 1017, 54617
EPOCHS = ("4", "6", "8")
GPU = "ed99edec-59db-f094-1d4e-cb4f654f0880"
SUFFIXES = ("add_suffix_b", "add_suffix_c")


def load_run(width, arm, plan, reference):
    base = ROOT / f"qwen_process_{width}_{SEED}_{ORDER_SEED}"
    assert base.with_suffix(".exit").read_text().strip() == "0"
    assert base.with_suffix(".log").read_text().splitlines()[-1].startswith(f"done {SEED} diffuse process ")
    run = json.loads(base.with_suffix(".json").read_text())
    prior = json.loads((ORIGINAL / base.with_suffix(".json").name).read_text())
    training, tests, metadata = arm
    assert run["dataset"] == prior["dataset"] == json.loads(json.dumps(metadata))
    assert run["order_seed"] == prior["order_seed"] == ORDER_SEED and run["gpu_uuid"] == prior["gpu_uuid"] == GPU
    for key in (*coverage.previous.BUDGET, "model", "support", "supervision", "labels_per_epoch", "torch"):
        if key not in ("epochs", "updates"):
            assert run[key] == prior[key]
    assert run["epochs"] == 8 and run["updates"] == 3672
    assert all(run[k] == v for k, v in reference["budget"].items() if k != "updates_per_epoch")
    assert run["ordered_training_rows_sha256"] == fingerprint(training["diffuse"]) == reference["training_sha256"][str(width)]
    assert run["ordered_test_rows_sha256"] == {k: fingerprint(v) for k, v in tests.items()} == reference["ordered_test_sha256"]
    assert run["checkpoint_updates"] == {k: 459 * int(k) for k in ("1", *EPOCHS)}
    assert list(run["metrics"]) == list(run["state_repairs"]) == ["1", *EPOCHS]
    assert list(run["earlier_terminal_interventions"]) == ["4", "6"]
    interventions = {**run["earlier_terminal_interventions"], "8": run["terminal_intervention"]}
    for phase in interventions.values():
        assert all(phase[k] == v for k, v in plan.items()) and phase["pair_sha256"] == reference["pair_sha256"]
        assert phase["evaluation_rows"] == reference["terminal_decodes_per_arm"] and phase["tokens_per_prediction"] == 6
        assert phase["predictions"].keys() == CONDITIONS.keys()
        assert all(len(v) == reference["intervention_pairs"] and all(len(x) == 6 for x in v)
                   for v in phase["predictions"].values())
    for epoch in ("1", *EPOCHS):
        assert run["metrics"][epoch].keys() == tests.keys()
        assert all(len(v["correct_final"]) == len(tests[k]) for k, v in run["metrics"][epoch].items())
        assert all(len(v) == len(tests[SPLIT]) for v in run["state_repairs"][epoch]["final"].values())
    return run, prior, {epoch: result["predictions"] for epoch, result in interventions.items()}


def fit_by_operator(correct, rows):
    last_ops = np.asarray([ops[-1] for _, ops, _ in rows])
    correct = np.asarray(correct)
    return {label: {"rows": int(mask.sum()), "pct": 100 * float(correct[mask].mean())}
            for label, mask in {"all": np.ones(len(rows), dtype=bool),
                                **{op: last_ops == op for op in sorted(set(last_ops))}}.items()}


def main():
    reference = json.loads(PREFLIGHT.read_text())["splits"][str(SEED)]
    arms = {w: make_coupled_data(SEED, w) for w in (6, 12)}
    assert arms[6][1] == arms[12][1]
    tests = arms[6][1]
    rows = tests[SPLIT]
    plan = pair_plan(rows, arms[6][0]["diffuse"], arms[12][0]["diffuse"], SEED, False)
    target = np.array([p["terminal_outputs"][1].ljust(6, "~") for p in plan["pairs"]])
    source = np.array([rows[p["donor_index"]][2][1].ljust(6, "~") for p in plan["pairs"]])
    seen = set.union(*(coverage.observed_transitions(arm[0]["diffuse"]) for arm in arms.values()))
    unseen_terminal = np.array([(ops[-1], states[1]) not in seen for _, ops, states in rows])
    test_terminal_ops = np.array([ops[-1] for _, ops, _ in rows])
    programs = [rows[p["recipient_index"]][1] for p in plan["pairs"]]
    last_ops = np.array([ops[-1] for ops in programs])
    suffix_mask = np.isin(last_ops, SUFFIXES)
    assert int(suffix_mask.sum()) == 202 and (source[suffix_mask] != target[suffix_mask]).all()
    main_summary = import_module("9_3_summarize_terminal_intervention").summarize
    loaded = {w: load_run(w, arm, plan, reference) for w, arm in arms.items()}
    result, gaps, deltas = {}, {}, {}
    for epoch in EPOCHS:
        predictions = {w: entry[2][epoch] for w, entry in loaded.items()}
        replacements = {w: np.asarray(p["replace_second"]) for w, p in predictions.items()}
        summary = main_summary(SEED, rows, plan, predictions)
        gaps[epoch] = summary["all"]["replace_second_follow"]["wide_minus_narrow_pp"]
        deltas[epoch] = (replacements[12] == target).astype(int) - (replacements[6] == target)
        narrow_gold, wide_gold = [np.asarray(loaded[width][0]["state_repairs"][epoch]["final"]["both"], dtype=int)
                                  for width in (6, 12)]
        gold_delta = wide_gold - narrow_gold
        gold_scopes = {"neither_seen": unseen_terminal,
                       **{op: test_terminal_ops == op for op in sorted(set(test_terminal_ops))}}
        result[epoch] = {
            "seen_training_input_fit": {w: fit_by_operator(run["metrics"][epoch]["seen_training_input"]["correct_final"],
                                                           tests["seen_training_input"])
                                        for w, (run, _, _) in loaded.items()},
            "heldout_final_pct": {w: {k: 100 * float(np.mean(v)) for k, v in run["state_repairs"][epoch]["final"].items()}
                                  for w, (run, _, _) in loaded.items()},
            "gold_prefix_exploratory": {name: {"rows": int(mask.sum()), "net_wide_correct": int(gold_delta[mask].sum()),
                                               "gap_pp": 100 * float(gold_delta[mask].mean())}
                                        for name, mask in gold_scopes.items()},
            "suffix_omission": {w: {name: {"rows": int(mask.sum()),
                                            "omitted": int(((p == source) & mask).sum()),
                                            "correct": int(((p == target) & mask).sum())}
                                    for name, mask in {"all": suffix_mask, **{op: last_ops == op for op in SUFFIXES}}.items()}
                                for w, p in replacements.items()},
            "terminal_intervention": summary,
        }
        print(epoch, "fit", [round(v["all"]["pct"], 3) for v in result[epoch]["seen_training_input_fit"].values()],
              "follow gap pp", round(gaps[epoch], 3), "suffix omissions",
              [v["all"]["omitted"] for v in result[epoch]["suffix_omission"].values()], flush=True)

    replication = {}
    for w, (run, prior, predictions) in loaded.items():
        old = prior["terminal_intervention"]["predictions"]
        replication[w] = {
            "standard_correctness_disagreements": {k: sum(a != b for a, b in zip(
                run["metrics"]["4"][k]["correct_final"], v["correct_final"], strict=True))
                for k, v in prior["metrics"]["4"].items()},
            "repair_correctness_disagreements": {k: sum(a != b for a, b in zip(
                run["state_repairs"]["4"]["final"][k], v, strict=True))
                for k, v in prior["state_repairs"]["4"]["final"].items()},
            "terminal_prediction_disagreements": {k: sum(a != b for a, b in zip(predictions["4"][k], v, strict=True))
                                                  for k, v in old.items()},
            "seen_fit_drift_pp": result["4"]["seen_training_input_fit"][w]["all"]["pct"]
            - 100 * float(np.mean(prior["metrics"]["4"]["seen_training_input"]["correct_final"])),
            "follow_drift_pp": 100 * float(np.mean(np.array(predictions["4"]["replace_second"]) == target)
                                           - np.mean(np.array(old["replace_second"]) == target)),
        }
    groups = np.array([[ops == u for ops in programs] for u in dict.fromkeys(programs)])
    draws = np.random.default_rng(97317).integers(len(groups), size=(10000, len(groups)))
    interval = np.percentile(100 * (groups @ (deltas["8"] - deltas["4"]))[draws].sum(axis=1)
                             / groups.sum(axis=1)[draws].sum(axis=1), [2.5, 97.5]).tolist()
    matched_fit = all(v["all"]["pct"] >= 98 for v in result["8"]["seen_training_input_fit"].values())
    report = {"checkpoints": result, "four_epoch_reproduction": replication,
              "gap_change_8_minus_4_pp": gaps["8"] - gaps["4"], "gap_change_program_bootstrap_95pct": interval,
              "both_fit_at_least_98_pct": matched_fit,
              "gap_at_most_half": gaps["8"] <= gaps["4"] / 2,
              "narrow_suffix_omissions_below_half": result["8"]["suffix_omission"][6]["all"]["omitted"]
              < result["4"]["suffix_omission"][6]["all"]["omitted"] / 2,
              "remaining_gap_trigger": matched_fit and gaps["8"] > 2
              and result["8"]["terminal_intervention"]["program_bootstrap_95pct"]["replace_second_follow"][0] > 0}
    (ROOT / "10_2_string_extension.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
