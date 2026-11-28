"""Audit and summarize the paired bit-vector experiments."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from stage_3_1_bitvector_programs import PAD, STATE_COUNT, generate


ROOT = Path("runs/irreversible")
FINAL = ROOT / "corrected"
MAIN_SEEDS = range(301, 307)
AUX_SEEDS = range(311, 315)
CHECKPOINTS = ("40", "80", "160")
ARMS = ("block", "diffuse")


def read(folder, pattern, seeds):
    return [json.loads((folder / pattern.format(seed=s)).read_text()) for s in seeds]


def matched(*arms, check_labels=True):
    keys = (
        "seed", "training_rows", "test_rows", "epochs", "optimizer_updates",
        "transformer_forwards_per_batch", "sequence_length", "parameters", "opcodes",
    )
    if check_labels:
        keys += ("labels",)
    for runs in zip(*arms, strict=True):
        assert all(all(run[k] == runs[0][k] for run in runs) for k in keys)


def mean_metrics(runs):
    summary = {}
    for epoch in CHECKPOINTS:
        outputs = [run["metrics"][epoch] for run in runs]
        means = {}
        for split in outputs[0]:
            first = outputs[0][split]
            means[split] = {key: (100 * np.mean([out[split][key] for out in outputs], axis=0)).tolist()
                            for key in first}
        summary[epoch] = means
    return summary


def endpoints(runs):
    return np.array([run["metrics"]["160"]["unseen"]["step_acc"][-1] for run in runs])


def contrast(delta):
    values = 100 * np.asarray(delta)
    mean = np.mean(values)
    margin = t.ppf(.975, len(values) - 1) * np.std(values, ddof=1) / np.sqrt(len(values))
    return {
        "mean_pp": float(mean), "seed_effects_pp": values.tolist(),
        "descriptive_t_interval_pp": [float(mean - margin), float(mean + margin)],
    }


def decoded_endpoint(runs):
    """Bounds after conditioning on both first predictions being correct."""
    data = []
    for run in runs:
        stats = run["metrics"]["160"]["unseen"]
        first, second, final = stats["step_acc"]
        trace = stats["trace_acc"]
        joint_low, joint_high = max(first + second - 1, trace), min(first, second)
        assert joint_high > 0 and joint_low > 0
        data.append((trace / joint_high, trace / joint_low, final))
    return (100 * np.mean(data, axis=0)).tolist()


def lookup_audit():
    for seed in (*MAIN_SEEDS, *AUX_SEEDS):
        programs, atoms, supports, _, _, _ = generate(seed)
        unseen = programs[~supports["block"] & ~supports["diffuse"]].reshape(-1, 9)
        # Each atomic row reveals exactly one known transition.
        atom_mask = atoms[:, 2:5] != int(PAD)
        lookup = {(int(row[2 + k]), int(row[1])): int(row[6 + k])
                  for row, k in zip(atoms, atom_mask.argmax(axis=1))}
        for row in unseen:
            state = int(row[1])
            for step in range(3):
                state = lookup[int(row[2 + step]), state]
                assert state == row[6 + step]
        assert np.all(np.bincount(unseen[:, 8]) == len(unseen) // 4)
        assert np.all(atom_mask.sum(axis=1) == 1)
        assert all(mask.sum() * STATE_COUNT + len(atoms) == 8640
                   for mask in supports.values())
    return 100.0


def main():
    result = {
        "lookup_unseen_percent": lookup_audit(),
        "main": {}, "auxiliary": {}, "mask_recheck": {}, "suffix_forks": {},
    }
    arm_runs = {}
    for mode in ("static", "latent", "grounded"):
        folder = ROOT if mode == "static" else FINAL
        arms = [read(folder, f"3_1_{mode}_{arm}_{{seed}}.json", MAIN_SEEDS) for arm in ARMS]
        matched(*arms)
        arm_runs[mode] = arms
        for arm, runs in zip(ARMS, arms):
            original = read(ROOT, f"3_1_{mode}_{arm}_{{seed}}.json", MAIN_SEEDS)
            if mode == "static":
                [invariant] = read(FINAL, f"3_1_static_{arm}_{{seed}}.json", [301])
                assert runs[0]["metrics"] == invariant["metrics"]
            result["mask_recheck"][f"{mode}/{arm}"] = contrast(endpoints(runs) - endpoints(original))
        result["main"][mode] = dict(zip(ARMS, [mean_metrics(arm) for arm in arms]))
        result["main"][mode]["diffuse_minus_block"] = contrast(endpoints(arms[1]) - endpoints(arms[0]))
    for i, arm in enumerate(ARMS):
        static = arm_runs["static"][i]
        latent = arm_runs["latent"][i]
        grounded = arm_runs["grounded"][i]
        matched(static, latent, grounded)
        result["main"][arm] = {
            "static_final_given_both_steps_correct_bounds_and_unconditional_percent": decoded_endpoint(static),
            "latent_minus_static": contrast(endpoints(latent) - endpoints(static)),
            "grounded_minus_latent": contrast(endpoints(grounded) - endpoints(latent)),
        }
        actual, auxiliary, outcome = [read(FINAL, f"3_2_{mode}_{arm}_{{seed}}.json", AUX_SEEDS)
                                      for mode in ("process", "input_aux", "outcome")]
        matched(actual, outcome, check_labels=False)
        assert all(p["labels"] - a["labels"] == 2 * 8192 * p["epochs"]
                   for p, a in zip(actual, outcome))
        matched(actual, auxiliary)
        result["auxiliary"][arm] = {
            "process": mean_metrics(actual), "input_aux": mean_metrics(auxiliary),
            "outcome": mean_metrics(outcome),
            "process_minus_input_aux": contrast(endpoints(actual) - endpoints(auxiliary)),
            "process_minus_outcome": contrast(endpoints(actual) - endpoints(outcome)),
            "input_aux_minus_outcome": contrast(endpoints(auxiliary) - endpoints(outcome)),
        }
    for mode in ("latent", "grounded"):
        for i, arm in enumerate(ARMS):
            trials = read(ROOT / "forks", f"3_3_{mode}_{arm}_{{seed}}.json", (301, 302))
            assert all(a["metrics"] == b["metrics"] for a, b in zip(trials, arm_runs[mode][i][:2]))
            result["suffix_forks"][f"{mode}/{arm}"] = [r["suffix_forks"] for r in trials]
    (ROOT / "3_recurrence_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for scale in ("main", "auxiliary"):
        for group, summary in result[scale].items():
            for name, item in summary.items():
                if "mean_pp" in item:
                    print(scale, group, name, np.round(item["mean_pp"], 4),
                          np.round(item["descriptive_t_interval_pp"], 4))


if __name__ == "__main__":
    main()
