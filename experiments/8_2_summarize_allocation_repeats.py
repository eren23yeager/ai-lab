"""Audit a crossed check of training order and random label assignment."""
import hashlib
import json
from importlib import import_module

import numpy as np


trial = import_module("7_1_allocate_step_labels")
prior = import_module("7_2_summarize_step_labels")
ROOT = trial.ROOT / "repeats"
CELLS = {
    "guided_t0": ("guided", 0, 0),
    "guided_t1": ("guided", 1, 0),
    "random_t0_a0": ("random", 0, 0),
    "random_t0_a1": ("random", 0, 1),
    "random_t1_a0": ("random", 1, 0),
    "random_t1_a1": ("random", 1, 1),
}


def summarize(seed, policy_bytes):
    rows, tests, metadata = trial.split_data(seed)
    n = len(metadata["heldout_inputs"])
    programs = len(tests[trial.PRIMARY]) // n
    ranks = np.random.default_rng(86200 + seed).integers(programs, size=(10000, programs))
    assignments = {a: trial.allocate(rows, json.loads(policy_bytes), seed, 58700 + seed if a else None)
                   for a in (0, 1)}
    assert assignments[0]["guided"] == assignments[1]["guided"]
    assert assignments[0]["random"] != assignments[1]["random"]
    data_fingerprint = trial.fingerprint(rows)
    test_fingerprints = {k: trial.fingerprint(v) for k, v in tests.items()}
    policy_fingerprint = hashlib.sha256(policy_bytes).hexdigest()
    runs = {}
    for cell, (arm, training, assignment) in CELLS.items():
        path = (ROOT / f"{seed}_{cell}.json") if training or assignment else trial.ROOT / f"{seed}_{arm}.json"
        run = json.loads(path.read_text())
        assert run["arm"] == arm and run["dataset"] == metadata
        assert run["ordered_training_rows_sha256"] == data_fingerprint
        assert run["ordered_test_rows_sha256"] == test_fingerprints
        assert run["policy_sha256"] == policy_fingerprint
        assert run["shuffle_seed"] == 43600 + seed + training * 10000
        assert run.get("random_seed") == (58700 + seed if assignment else None)
        assert run["allocation_sha256"] == trial.fingerprint(list(assignments[assignment][arm].items()))
        assert run["unique_intermediate_labels"] == {"1": 1894, "2": 5882}
        assert run["label_exposures_per_epoch"] == {"0": 1728, "1": 3788, "2": 11764}
        assert run["updates"] == 2160 and run["label_tokens_total"] == 787968
        ref = runs.get("guided_t0", run)
        assert run["gpu_uuid"] == ref["gpu_uuid"]
        assert all(run[key] == ref[key] for key in prior.BUDGET_FIELDS if key != "shuffle_seed")
        runs[cell] = run
    checkpoints = {}
    for epoch in ("1", "4"):
        scores = {}
        for name, run in runs.items():
            metrics = run["metrics"][epoch]
            assert metrics.keys() == tests.keys()
            for split, values in metrics.items():
                array = np.asarray(values["correct_final"])
                assert array.dtype == bool and len(array) == len(tests[split])
                assert np.isclose(array.mean(), values["accuracy"])
                if split == trial.PRIMARY:
                    scores[name] = array.reshape(programs, n)
        guided = {f"t{t}_a{a}": prior.compare(scores[f"guided_t{t}"], scores[f"random_t{t}_a{a}"], ranks)
                  for t in (0, 1) for a in (0, 1)}
        accuracy = {k: 100 * float(v.mean()) for k, v in scores.items()}
        checkpoints[epoch] = {
            "double_heldout_pct": accuracy,
            "seen_training_pct": {cell: 100 * r["metrics"][epoch]["seen_training_input"]["accuracy"]
                                  for cell, r in runs.items()},
            "guided_minus_random": guided,
            "shuffle_change_pp": {
                "guided": accuracy["guided_t1"] - accuracy["guided_t0"],
                **{f"random_a{a}": accuracy[f"random_t1_a{a}"] - accuracy[f"random_t0_a{a}"] for a in (0, 1)},
            },
            "permutation_change_pp": {
                f"random_t{t}": accuracy[f"random_t{t}_a1"] - accuracy[f"random_t{t}_a0"] for t in (0, 1)
            },
        }
    return {"checkpoints": checkpoints, "gpu_uuid": runs["guided_t0"]["gpu_uuid"],
            "runtime_s": {k: r["elapsed_s"] for k, r in runs.items()}}


def main():
    policy = (trial.ROOT / "7_1_policy.json").read_bytes()
    result = {seed: summarize(seed, policy) for seed in trial.HOLDOUT}
    assert len({r["gpu_uuid"] for r in result.values()}) == 2
    (ROOT / "8_2_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for seed, split in result.items():
        for epoch, m in split["checkpoints"].items():
            print(seed, epoch, {k: round(v, 3) for k, v in m["double_heldout_pct"].items()})
            print("guided_minus_random", {
                k: round(v["difference_pp"], 3) for k, v in m["guided_minus_random"].items()
            })
            print("shuffle", m["shuffle_change_pp"], "permutation", m["permutation_change_pp"])


if __name__ == "__main__":
    main()
