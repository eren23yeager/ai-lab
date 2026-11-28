"""Summarize paired runs and verify matched budgets before calculating effects."""
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import t


RUNS = Path("runs/composition")


def read(template, seeds):
    return [json.loads((RUNS / template.format(seed=seed)).read_text()) for seed in seeds]


def checked_budget(*arms):
    for trials in zip(*arms, strict=True):
        for field in ("seed", "epochs", "updates", "input_tokens", "supervised_labels"):
            assert len({trial[field] for trial in trials}) == 1, field


def means(runs, split, metric=None):
    def get(run, epoch):
        value = run["metrics"][epoch][split]
        return value if metric is None else value[metric]
    return {
        epoch: round(100 * float(np.mean([get(run, epoch) for run in runs])), 4)
        for epoch in ("60", "120", "240")
    }


def finals(runs, metric=None):
    values = [run["metrics"]["240"]["unseen"] for run in runs]
    return np.array(values if metric is None else [score[metric] for score in values])


def paired(values):
    difference = np.asarray(values) * 100
    mean = np.mean(difference)
    margin = t.ppf(.975, len(difference) - 1) * np.std(difference, ddof=1) / np.sqrt(len(difference))
    return {
        "mean_pp": round(float(mean), 4),
        "seed_differences_pp": difference.round(4).tolist(),
        "descriptive_t_interval_pp": [round(float(mean - margin), 4), round(float(mean + margin), 4)],
    }


def main():
    result = {}
    for family in ("permutation", "affine"):
        effect = {}
        arms = {(kind, arm): read(f"2_1_{family}_{kind}_{arm}_{{seed}}.json", range(201, 207))
                for kind, arm in itertools.product(("outcome", "process"), ("block", "diffuse"))}
        checked_budget(*arms.values())
        for kind in ("outcome", "process"):
            block, diffuse = arms[kind, "block"], arms[kind, "diffuse"]
            effect[kind] = finals(diffuse) - finals(block)
            result[family, kind] = {
                "block": {k: means(block, k) for k in ("unseen", "seen", "atoms")},
                "diffuse": {k: means(diffuse, k) for k in ("unseen", "seen", "atoms")},
                "diffuse_minus_block": paired(effect[kind]),
            }
        result[family, "interaction"] = paired(effect["process"] - effect["outcome"])

    axes = [read(f"2_1_axis_{axis}_{{seed}}.json", range(211, 215)) for axis in range(3)]
    checked_budget(*axes)
    geometry = {
        "arms": [{k: means(arm, k) for k in ("unseen", "seen", "atoms")} for arm in axes],
        "outer_mean_minus_inner": paired((finals(axes[0]) + finals(axes[2])) / 2 - finals(axes[1])),
    }
    feedback, allocation = {}, {}
    for arm in ("block", "diffuse"):
        states = {k: read(f"2_4_{k}_{arm}_{{seed}}.json", range(221, 225))
                  for k in ("placeholder", "feedback")}
        checked_budget(*states.values())
        rechecked = read(f"recheck_2_4_feedback_{arm}_{{seed}}.json", [221])[0]
        for epoch in ("60", "120", "240"):
            original = states["feedback"][0]["metrics"][epoch]
            for split, values in original.items():
                assert all(rechecked["metrics"][epoch][split][key] == value
                           for key, value in values.items())
        edited = [rechecked, *states["feedback"][1:]]
        feedback[arm] = {
            k: {metric: means(runs, "unseen", metric) for metric in ("final", "whole_trace", "teacher_final")}
            for k, runs in states.items()
        }
        feedback[arm]["follow_state_edit"] = means(edited, "unseen", "edited_state_final")
        feedback[arm]["feedback_minus_placeholder"] = paired(
            finals(states["feedback"], "final") - finals(states["placeholder"], "final")
        )
        budget = {k: read(f"2_5_{k}_{arm}_{{seed}}.json", range(231, 235)) for k in ("uniform", "balanced")}
        checked_budget(*budget.values())
        allocation[arm] = {
            k: {"unseen": means(runs, "unseen", "final"), "seen": means(runs, "seen", "final"),
                "mean_transitions": float(np.mean([r["covered_transitions"] for r in runs]))}
            for k, runs in budget.items()
        }
        allocation[arm]["balanced_minus_uniform"] = paired(
            finals(budget["balanced"], "final") - finals(budget["uniform"], "final")
        )
    summary = {
        "matched_supervision": {"/".join(k): v for k, v in result.items()},
        "axis_geometry": geometry, "state_feedback": feedback, "trace_allocation": allocation,
    }
    (RUNS / "2_composition_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
