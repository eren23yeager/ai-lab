"""Compare paired coverage and state repairs on the original and rotated splits."""
import argparse
import hashlib
import json
from importlib import import_module
from pathlib import Path

import numpy as np

from stage_6_1_list_programs import BANKS, encode, executions, inputs_by_support, make_list_data


previous = import_module("6_2_summarize_list_domain")
ROOT = Path("runs/coverage_recheck")
SPLIT = "unseen_new_input"


def observed_transitions(rows):
    return {(op, source) for x, ops, states in rows
            for op, source in zip(ops, (x, *states[:-1]), strict=True)}


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def program_signatures(programs):
    domain, _, states, _ = executions()
    indexes = [{op[0]: i for i, op in enumerate(bank)} for bank in BANKS]
    keys = [tuple(index[op] for index, op in zip(indexes, program, strict=True))
            for program in programs]
    return {tuple(states[key][x][-1] for x in domain) for key in keys}


def endpoint(runs, epoch, unseen_second, input_count, draws):
    signals = {}
    first_correct = {}
    for width, run in runs.items():
        repairs = run["state_repairs"][epoch]
        signals[width] = {
            "second_state": repairs["native_second"],
            "free_final": run["metrics"][epoch][SPLIT]["correct_final"],
            **repairs["final"],
        }
        first_correct[width] = np.asarray(repairs["native_first"]).reshape(-1, input_count)
    both_first = first_correct[6] & first_correct[12]
    masks = {
        "all": np.ones_like(both_first),
        "unseen_second_transition": unseen_second,
        "both_first_correct": both_first,
        "both_first_correct_and_unseen_second_transition": both_first & unseen_second,
    }
    scores = {width: {k: np.asarray(x, dtype=bool).reshape(-1, input_count) for k, x in run.items()}
              for width, run in signals.items()}
    gaps = {k: 100 * (scores[12][k].astype(int) - scores[6][k]) for k in scores[6]}
    reduction = gaps["native"] - gaps["second"]
    result = {}
    for name, mask in masks.items():
        assert mask.any()
        result[name] = {
            "rows": int(mask.sum()),
            "narrow_wide_pct": {k: [100 * float(scores[w][k][mask].mean()) for w in (6, 12)]
                                for k in gaps},
            "wide_minus_narrow_pp": {k: float(delta[mask].mean()) for k, delta in gaps.items()},
            "gap_reduction_pp": float(reduction[mask].mean()),
            "repair_rescued_hurt": {str(w): {
                k: [int((scores[w][k] & ~scores[w]["native"] & mask).sum()),
                    int((~scores[w][k] & scores[w]["native"] & mask).sum())]
                for k in ("first", "second", "both")} for w in (6, 12)},
        }
    result["all"]["program_bootstrap_95pct"] = {
        k: np.percentile(delta.mean(axis=1)[draws].mean(axis=1), [2.5, 97.5]).tolist()
        for k, delta in {**gaps, "gap_reduction": reduction}.items()
    }
    return result


def summarize(seed, offset, run_root):
    narrow, tests, metadata = make_list_data(seed, 6, offset)
    wide, wide_tests, wide_metadata = make_list_data(seed, 12, offset)
    assert tests == wide_tests and narrow["diffuse"][-1728:] == wide["diffuse"][-1728:]
    rows = tests[SPLIT]
    input_count = len(metadata["heldout_inputs"])
    programs = [ops for _, ops, _ in rows[::input_count]]
    assert len(rows) == len(programs) * input_count
    assert all(all(ops == row[1] for row in rows[i * input_count:(i + 1) * input_count])
               for i, ops in enumerate(programs))
    runs = {w: json.loads((run_root / f"qwen_process_{w}_{seed}.json").read_text()) for w in (6, 12)}
    assert runs[6]["dataset"] == metadata and runs[12]["dataset"] == wide_metadata
    assert all(runs[6][key] == runs[12][key] for key in (*previous.BUDGET, "labels_per_epoch", "model"))
    assert all(r["updates"] == 2160 and r["labels_per_epoch"] == 290304
               and r["training_examples"] == 17280 for r in runs.values())
    if offset:
        assert all(r["list_program_offset"] == offset for r in runs.values())
        assert runs[6]["gpu_uuid"] == runs[12]["gpu_uuid"]
    seen = observed_transitions(narrow["diffuse"]) | observed_transitions(wide["diffuse"])
    novel = np.array([(ops[1], states[0]) not in seen for _, ops, states in rows]).reshape(-1, input_count)
    draws = np.random.default_rng(85200 + seed).integers(len(programs), size=(10000, len(programs)))
    return {
        "programs": programs,
        "rows": len(rows),
        "heldout_inputs": metadata["heldout_inputs"],
        "training_rows_sha256": {"6": fingerprint(narrow["diffuse"]), "12": fingerprint(wide["diffuse"])},
        "ordered_test_rows_sha256": fingerprint(rows),
        "budget": {key: runs[6][key] for key in (*previous.BUDGET, "labels_per_epoch", "model")},
        "runtime": {str(w): {k: r[k] for k in ("elapsed_s", "peak_memory_gib", "gpu_uuid") if k in r}
                    for w, r in runs.items()},
        "checkpoints": {e: endpoint(runs, e, novel, input_count, draws) for e in ("1", "4")},
        "terminal_operation_errors_exploratory": {
            epoch: {str(w): previous.errors_by_terminal_operation(rows, run["state_repairs"][epoch])
                    for w, run in runs.items()} for epoch in ("1", "4")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", action="store_true")
    args = parser.parse_args()
    seeds, offset, run_root = ((601, 602), 0, ROOT.parent / "list_domain") if args.historical else (
        (825, 848), 3, ROOT
    )
    result = {seed: summarize(seed, offset, run_root) for seed in seeds}
    if offset:
        past_programs = {ops for seed in (601, 602, 714, 719)
                         for _, ops, _ in make_list_data(seed, 6)[1][SPLIT]}
        past_signatures = program_signatures(past_programs)
        past_inputs = {encode(x) for seed in (601, 602) for group in inputs_by_support(seed) for x in group}
        for values in result.values():
            assert not past_programs.intersection(values["programs"])
            assert not past_signatures.intersection(program_signatures(values["programs"]))
            assert not past_inputs.intersection(values["heldout_inputs"])
        assert not set(result[825]["heldout_inputs"]).intersection(result[848]["heldout_inputs"])
        assert len({part["runtime"]["6"]["gpu_uuid"] for part in result.values()}) == 2
    name = "8_1_existing_reanalysis.json" if args.historical else "8_1_new_coverage.json"
    (ROOT / name).write_text(json.dumps(result, indent=2) + "\n")
    for seed, part in result.items():
        for epoch, masks in part["checkpoints"].items():
            for label, m in masks.items():
                print(seed, epoch, label, m["rows"],
                      {k: round(v, 3) for k, v in m["wide_minus_narrow_pp"].items()},
                      round(m["gap_reduction_pp"], 3))


if __name__ == "__main__":
    main()
