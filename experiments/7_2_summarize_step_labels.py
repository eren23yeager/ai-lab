"""Audit label budgets and report paired held-out allocation contrasts."""
import hashlib
import json
from collections import Counter
from importlib import import_module

import numpy as np


trial = import_module("7_1_allocate_step_labels")
BUDGET_FIELDS = (
    "model", "epochs", "updates", "batch_size", "original_rows_per_epoch",
    "prompt_width_with_query", "forward_tokens_total", "label_tokens_total",
    "shuffle_seed", "allocation_seed", "torch", "cuda", "transformers",
)
CONTRASTS = (
    ("second", "first"), ("guided", "random"), ("guided", "first"), ("guided", "second"),
)


def compare(a, b, bootstrap):
    delta = 100 * (a.astype(int) - b).mean(axis=1)
    return {
        "difference_pp": float(delta.mean()),
        "program_bootstrap_95pct": np.percentile(delta[bootstrap].mean(axis=1), [2.5, 97.5]).tolist(),
        "program_wins_ties_losses": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
        "per_program_pp": delta.tolist(),
    }


def summarize(seed, policy_bytes):
    rows, tests, metadata = trial.split_data(seed)
    primary = tests[trial.PRIMARY]
    input_count = len(metadata["heldout_inputs"])
    programs = [ops for _, ops, _ in primary[::input_count]]
    assert len(programs) * input_count == len(primary)
    assert all(all(ops == row[1] for row in primary[i * input_count:(i + 1) * input_count])
               for i, ops in enumerate(programs))
    runs = {arm: json.loads((trial.ROOT / f"{seed}_{arm}.json").read_text()) for arm in trial.ARMS}
    reference = runs["guided"]
    allocations = trial.allocate(rows, json.loads(policy_bytes), seed)
    states = {(x, ops): gold for x, ops, gold in rows if len(gold) == 3}
    content = {}
    for arm, run in runs.items():
        assigned = allocations[arm]
        assert run["arm"] == arm and run["dataset"] == metadata
        assert run["policy_sha256"] == hashlib.sha256(policy_bytes).hexdigest()
        assert run["ordered_training_rows_sha256"] == trial.fingerprint(rows)
        assert run["ordered_test_rows_sha256"] == {k: trial.fingerprint(v) for k, v in tests.items()}
        assert run["allocation_sha256"] == trial.fingerprint(list(assigned.items()))
        assert all(run[field] == reference[field] for field in BUDGET_FIELDS)
        counts = Counter(assigned.values())
        assert run["unique_intermediate_labels"] == {str(stage): n for stage, n in counts.items()}
        assert run["label_exposures_per_epoch"] == {"0": 1728, **{str(s): 2 * n for s, n in counts.items()}}
        assert run["updates"] == 2160 and run["label_tokens_total"] == 787968
        assert run["original_rows_per_epoch"] == 17280
        values = [states[key][stage - 1] for key, stage in assigned.items()]
        content[arm] = {"non_padding_value_tokens": sum(map(len, values)),
                        "empty_states": sum(not state for state in values)}
    assert runs["guided"]["unique_intermediate_labels"] == runs["random"]["unique_intermediate_labels"]
    assert runs["guided"]["allocation_sha256"] != runs["random"]["allocation_sha256"]

    rng = np.random.default_rng(75200 + seed)
    bootstrap = rng.integers(len(programs), size=(10_000, len(programs)))
    middle = np.array([ops[1] for ops in programs])
    checkpoints = {}
    for epoch in ("1", "4"):
        scores = {}
        rates = {}
        for arm, run in runs.items():
            metrics = run["metrics"][epoch]
            rates[arm] = {}
            for name, part in tests.items():
                correct = np.array(metrics[name]["correct_final"], dtype=bool)
                assert len(correct) == len(part) and np.isclose(correct.mean(), metrics[name]["accuracy"])
                rates[arm][name] = 100 * float(correct.mean())
                if name == trial.PRIMARY:
                    scores[arm] = correct.reshape(len(programs), input_count)
        contrasts = {f"{a}_minus_{b}": compare(scores[a], scores[b], bootstrap) for a, b in CONTRASTS}
        best_fixed = max(("first", "second"), key=lambda arm: rates[arm][trial.PRIMARY])
        by_middle = {}
        for op in sorted(set(middle)):
            mask = middle == op
            by_middle[op] = {
                "programs": int(mask.sum()),
                "final_pct": {arm: 100 * float(score[mask].mean()) for arm, score in scores.items()},
            }
        checkpoints[epoch] = {
            "final_pct": rates, "contrasts": contrasts, "best_fixed": best_fixed,
            "by_middle_operation_exploratory": by_middle,
        }

    return {
        "test_programs": programs, "test_inputs": input_count, "test_rows": len(primary),
        "budget": {field: reference[field] for field in BUDGET_FIELDS},
        "allocation_by_middle": {arm: run["allocation_by_middle"] for arm, run in runs.items()},
        "unique_intermediate_labels": {arm: run["unique_intermediate_labels"] for arm, run in runs.items()},
        "unique_intermediate_label_content": content,
        "run_hardware": {
            arm: {key: run[key] for key in ("gpu_uuid", "peak_memory_gib", "elapsed_s")}
            for arm, run in runs.items()
        },
        "checkpoints": checkpoints,
    }


def main():
    policy_bytes = (trial.ROOT / "7_1_policy.json").read_bytes()
    splits = {seed: summarize(seed, policy_bytes) for seed in trial.HOLDOUT}
    assert len({run["gpu_uuid"] for split in splits.values() for run in split["run_hardware"].values()}) == 2
    result = {"policy_sha256": hashlib.sha256(policy_bytes).hexdigest(), "splits": splits}
    (trial.ROOT / "7_2_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for seed, split in splits.items():
        for epoch, checkpoint in split["checkpoints"].items():
            print(seed, epoch, {a: round(m[trial.PRIMARY], 2) for a, m in checkpoint["final_pct"].items()})
            for name, contrast in checkpoint["contrasts"].items():
                print(name, round(contrast["difference_pp"], 3),
                      [round(x, 3) for x in contrast["program_bootstrap_95pct"]],
                      contrast["program_wins_ties_losses"])


if __name__ == "__main__":
    main()
