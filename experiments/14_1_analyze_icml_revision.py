"""Recompute the post hoc ICML revision diagnostics from saved row evaluations."""

from importlib import import_module
import json
from pathlib import Path

import numpy as np

from stage_6_1_list_programs import BANKS, SYMBOLS


study = import_module("12_2_audit_icml_replication")
OUTPUT = Path("runs/icml_revision")
DECODE = {symbol: value for value, symbol in SYMBOLS.items()}


def second_accuracy(scores, mask):
    rows = int(mask.sum())
    correct = [int((scores[w] & mask).sum()) for w in study.WIDTHS]
    net = correct[1] - correct[0]
    return {
        "rows": rows, "correct_narrow_wide": correct, "net_correct": net,
        "accuracy_narrow_wide_pct": [100 * count / rows for count in correct] if rows else None,
        "gap_pp": 100 * net / rows if rows else None,
    }


def repair_counts(repairs):
    native, fixed = (np.asarray(repairs["final"][key]) for key in ("native", "second"))
    wrong_second = ~np.asarray(repairs["native_second"])
    rescued, hurt = fixed & ~native, native & ~fixed
    counts = {
        "native_second_errors": int(wrong_second.sum()),
        "final_rescued": int(rescued.sum()),
        "final_hurt": int(hurt.sum()),
        "rescued_given_wrong_second": int((rescued & wrong_second).sum()),
    }
    return counts, rescued.astype(int) - hurt.astype(int)


def multiset(encoded):
    return tuple(sorted(DECODE[symbol] for symbol in encoded))


def analyze_pair(name, spec, runs, primary):
    designs = {w: study.make_list_data(spec["split"], w, spec["offset"]) for w in study.WIDTHS}
    train, tests, meta = designs[6]
    assert tests == designs[12][1], name
    for w, (training, _, _) in designs.items():
        assert study.fingerprint(training["diffuse"]) == spec["train_sha256"][str(w)], (name, w)
    rows = tests[study.SPLIT]
    assert study.fingerprint(rows) == spec["test_sha256"][study.SPLIT], name
    inputs = meta["heldout_inputs"]
    assert len(inputs) == 72
    assert len(rows) % len(inputs) == 0
    for start in range(0, len(rows), len(inputs)):
        block = rows[start:start + len(inputs)]
        assert [x for x, _, _ in block] == inputs and all(ops == block[0][1] for _, ops, _ in block)

    # Match the frozen audit's exact transition definition and program draws.
    seen = set.union(*(study.coverage.observed_transitions(arm[0]["diffuse"]) for arm in designs.values()))
    fixed = np.array([(ops[1], states[0]) not in seen for _, ops, states in rows])
    all_rows = np.ones_like(fixed)
    fixed_rows = [row for row, keep in zip(rows, fixed, strict=True) if keep]
    n_programs = len(rows) // len(inputs)
    draws = np.random.default_rng(85200 + spec["split"]).integers(n_programs, size=(10000, n_programs))

    repairs = {w: runs[w]["state_repairs"]["4"] for w in study.WIDTHS}
    scores = {w: np.asarray(v["second_after_first_repair"]) for w, v in repairs.items()}
    delta = scores[12].astype(int) - scores[6]
    direct = {}
    for scope, mask in (("all", all_rows), ("fixed_unseen", fixed)):
        counts = mask.reshape(n_programs, -1).sum(axis=1)[draws].sum(axis=1)
        net = (delta * mask).reshape(n_programs, -1).sum(axis=1)[draws].sum(axis=1)
        assert np.all(counts > 0)
        direct[scope] = {**second_accuracy(scores, mask),
                         "program_bootstrap_95pct": np.percentile(100 * net / counts, [2.5, 97.5]).tolist()}
    assert direct["fixed_unseen"]["rows"] == primary["unseen_second_transition"]["rows"], name

    counts, net_repair = zip(*(repair_counts(repairs[w]) for w in study.WIDTHS), strict=True)
    for w, arm in zip(study.WIDTHS, counts, strict=True):
        assert [arm["final_rescued"], arm["final_hurt"]] == primary["all"]["repair_rescued_hurt"][str(w)]["second"], (name, w)
    contrast = net_repair[0] - net_repair[1]
    repair_pp = 100 * int(contrast.sum()) / len(rows)
    assert np.isclose(repair_pp, primary["all"]["gap_reduction_pp"], rtol=0, atol=1e-12), name

    operators = {}
    for op, *_ in BANKS[1]:
        mask = fixed & np.array([ops[1] == op for _, ops, _ in rows])
        entry = second_accuracy(scores, mask)
        operators[op] = {**entry, "contribution_pp": 100 * entry["net_correct"] / int(fixed.sum())}
    for key in ("rows", "net_correct"):
        assert sum(entry[key] for entry in operators.values()) == direct["fixed_unseen"][key], (name, key)

    orbits = []
    orbit_keys = [multiset(x) for x in inputs]
    for values in dict.fromkeys(orbit_keys):
        orbit = np.tile([key == values for key in orbit_keys], n_programs)
        assert orbit.sum() == n_programs * 12
        orbits.append({
            "multiset": list(values),
            "fixed_unseen": second_accuracy(scores, fixed & orbit),
            "fixed_unseen_leave_one_out": second_accuracy(scores, fixed & ~orbit),
            "all": second_accuracy(scores, orbit),
            "all_leave_one_out": second_accuracy(scores, ~orbit),
            "all_repair_pp": 100 * float(contrast[orbit].mean()),
            "all_repair_leave_one_out_pp": 100 * float(contrast[~orbit].mean()),
        })
    assert len(orbits) == 6
    assert sum(v["fixed_unseen"]["net_correct"] for v in orbits) == direct["fixed_unseen"]["net_correct"]
    return {
        "split": spec["split"], "model": spec["model"], "order": spec["order"],
        "ordered_test_rows_sha256": study.fingerprint(rows),
        "ordered_fixed_unseen_rows_sha256": study.fingerprint(fixed_rows),
        "direct_second_state": direct,
        "repair_counts_narrow_wide": counts, "prespecified_repair_pp": repair_pp,
        "fixed_unseen_by_second_operator": operators, "heldout_input_orbits": orbits,
    }


def terminal_fit(rows, correct):
    return {op: {"rows": sum(row[1][-1] == op for row in rows),
                 "correct": sum(ok and row[1][-1] == op for row, ok in zip(rows, correct, strict=True))}
            for op, *_ in BANKS[2]}


def gemma_fit(spec, original):
    name = "gemma_848_44448"
    train, tests, _ = study.make_list_data(spec["split"], 6, spec["offset"])
    wide, wide_tests, _ = study.make_list_data(spec["split"], 12, spec["offset"])
    seen = "seen_training_input"
    rows = tests[seen]
    inputs = {x for x, _, _ in rows}
    programs = {ops for _, ops, _ in rows}
    narrow_orbits, wide_orbits = ({multiset(x) for x, ops, _ in arm["diffuse"] if len(ops) == 3}
                                 for arm in (train, wide))
    input_multisets = {multiset(x) for x in inputs}
    assert tests == wide_tests and len(rows) == len(inputs) * len(programs) == 1296
    assert len(inputs) == 12 and len(programs) == 108 and len(input_multisets) == 1
    assert input_multisets <= narrow_orbits <= wide_orbits and len(narrow_orbits) == 6 and len(wide_orbits) == 12
    assert set(rows) <= set(train["diffuse"]) <= set(wide["diffuse"])
    assert study.fingerprint(rows) == spec["test_sha256"][seen]

    result = {}
    for w, gpu in zip(study.WIDTHS, (0, 1), strict=True):
        extended = study.audit(name, {**spec, "gpu": gpu}, w, 8)
        arm = result[str(w)] = {}
        for epoch in ("4", "8"):
            if epoch == "4":
                for field in ("metrics", "state_repairs"):
                    assert extended[field][epoch] == original[w][field][epoch], (name, w, field)
            arm[epoch] = {
                "seen_training_input": terminal_fit(rows, extended["metrics"][epoch][seen]["correct_final"]),
                "heldout_both_states": terminal_fit(tests[study.SPLIT], extended["state_repairs"][epoch]["final"]["both"]),
            }
    return {
        "pair": name, "seen_rows": len(rows), "seen_programs": len(programs),
        "seen_input_multiset": list(next(iter(input_multisets))),
        "seen_permutations": len(inputs), "shared_training_orbits": len(narrow_orbits),
        "wide_only_training_orbits": len(wide_orbits - narrow_orbits),
        "ordered_seen_rows_sha256": study.fingerprint(rows), "arms": result,
    }


def rebuild():
    manifest = json.loads(study.MANIFEST.read_text())
    assert len(manifest) == 8
    primary = json.loads((study.ROOT / "12_3_results.json").read_text())["primary"]
    assert manifest.keys() == primary.keys()
    pairs, fixed_fingerprints = {}, {}
    for name, spec in manifest.items():
        runs = {w: study.audit(name, spec, w, 4) for w in study.WIDTHS}
        pair = analyze_pair(name, spec, runs, primary[name]["checkpoints"]["4"])
        digest = pair["ordered_fixed_unseen_rows_sha256"]
        assert fixed_fingerprints.setdefault(spec["split"], digest) == digest, name
        pairs[name] = pair
        if name == "gemma_848_44448":
            fit_runs = runs
    return {"analysis": "post hoc", "epoch": 4, "pairs": pairs,
            "gemma_848_fit": gemma_fit(manifest["gemma_848_44448"], fit_runs)}


if __name__ == "__main__":
    result = rebuild()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "14_1_revision_results.json").write_text(json.dumps(result, indent=2) + "\n")
