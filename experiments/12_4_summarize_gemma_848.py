"""Audit the post hoc Gemma 848 extension and pair the four-to-eight-epoch change."""

from collections import Counter
from importlib import import_module
import json

import numpy as np


study = import_module("12_2_audit_icml_replication")
terminal = import_module("9_3_summarize_terminal_intervention")
OUTPUT = study.ROOT / "12_4_gemma_848_results.json"


def errors_by_terminal(rows, correct):
    return dict(sorted(Counter(ops[-1] for (_, ops, _), ok in zip(rows, correct, strict=True) if not ok).items()))


def rebuild():
    manifest = json.loads(study.MANIFEST.read_text())
    name = "gemma_848_44448"
    spec = manifest[name]
    original = {w: study.audit(name, spec, w, 4) for w in study.WIDTHS}
    extended = {w: study.audit(name, {**spec, "gpu": gpu}, w, 8)
                for w, gpu in zip(study.WIDTHS, (0, 1), strict=True)}
    for w in study.WIDTHS:
        before, after = original[w], extended[w]
        for field in ("parameters", "trainable", "torch"):
            assert before[field] == after[field], (w, field)
        for epoch in ("1", "4"):
            for field in ("metrics", "state_repairs"):
                assert before[field][epoch] == after[field][epoch], (w, epoch, field)
        assert before["terminal_intervention"] == after["earlier_terminal_interventions"]["4"], w

    primary = json.loads((study.ROOT / "12_3_results.json").read_text())["primary"]
    train, tests, metadata = study.make_list_data(spec["split"], 6, spec["offset"])
    wide = study.make_list_data(spec["split"], 12, spec["offset"])[0]
    rows = tests[study.SPLIT]
    input_count = len(metadata["heldout_inputs"])
    program_count = len(rows) // input_count
    draws = np.random.default_rng(85200 + spec["split"]).integers(program_count, size=(10000, program_count))
    narrow_keys, wide_keys = [study.coverage.observed_transitions(arm["diffuse"]) for arm in (train, wide)]
    seen_keys = narrow_keys | wide_keys
    unseen_second = np.array([(ops[1], states[0]) not in seen_keys
                              for _, ops, states in rows]).reshape(-1, input_count)
    seen_narrow, seen_wide = (np.array([(ops[-1], states[1]) in keys for _, ops, states in rows])
                              for keys in (narrow_keys, wide_keys))
    assert np.all(~seen_narrow | seen_wide)
    plan = study.pair_plan(rows, train["diffuse"], wide["diffuse"], spec["split"], True)
    intervention = terminal.summarize(spec["split"], rows, plan,
                                      {w: r["terminal_intervention"]["predictions"] for w, r in extended.items()})
    checkpoints = {e: study.coverage.endpoint(extended, e, unseen_second, input_count, draws)["all"]
                   for e in ("4", "8")}
    gold_gaps = {e: np.asarray(extended[12]["state_repairs"][e]["final"]["both"], dtype=int)
                 - np.asarray(extended[6]["state_repairs"][e]["final"]["both"], dtype=int)
                 for e in checkpoints}
    gold_change = 100 * (gold_gaps["8"] - gold_gaps["4"]).reshape(-1, input_count).mean(axis=1)
    exposure = {e: {label: {"rows": int(mask.sum()), "gap_pp": 100 * float(gaps[mask].mean()),
                             "contribution_pp": 100 * int(gaps[mask].sum()) / len(gaps)}
                    for label, mask in (("both_seen", seen_narrow), ("wide_only_seen", seen_wide & ~seen_narrow),
                                        ("neither_seen", ~seen_wide))}
                for e, gaps in gold_gaps.items()}
    reference = primary["gemma_848_54448"]
    reference_runs = {w: study.audit("gemma_848_54448", manifest["gemma_848_54448"], w, 4) for w in study.WIDTHS}
    seen = "seen_training_input"
    terminal_errors = {
        label: {w: {"seen_final": errors_by_terminal(tests[seen], run["metrics"][e][seen]["correct_final"]),
                    "both_states": errors_by_terminal(rows, run["state_repairs"][e]["final"]["both"])}
                for w, run in runs.items()}
        for label, runs, e in (("44448_epoch_4", original, "4"), ("44448_epoch_8", extended, "8"),
                               ("54448_epoch_4", reference_runs, "4"))
    }
    return {
        "order": spec["order"],
        "fit_pct": {e: {w: study.fit(run, e) for w, run in extended.items()} for e in ("1", "4", "8")},
        "all_rows": checkpoints,
        "gold_prefix_exposure": exposure,
        "terminal_errors": terminal_errors,
        "following": {"4": primary[name]["terminal_intervention"]["all"]["replace_second_follow"],
                      "8": intervention["all"]["replace_second_follow"]},
        "gold_gap_change_pp": float(gold_change.mean()),
        "gold_gap_change_program_bootstrap_95pct": np.percentile(gold_change[draws].mean(axis=1), [2.5, 97.5]).tolist(),
        "reference_54448_epoch_4": {"fit_pct": reference["fit_pct"]["4"],
                                    "all_rows": reference["checkpoints"]["4"]["all"],
                                    "following": reference["terminal_intervention"]["all"]["replace_second_follow"]},
    }


if __name__ == "__main__":
    result = rebuild()
    with OUTPUT.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
