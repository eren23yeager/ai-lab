"""Audit the shared holdout and summarize paired coverage and repair effects."""
import itertools
import json
from pathlib import Path

import numpy as np

from stage_5_1_coupled_strings import make_coupled_data
from stage_6_1_list_programs import make_list_data


ROOT = Path("runs/list_domain")
SPLIT = "unseen_new_input"
CHECKPOINTS = ("1", "4")
CONFIGURATIONS = tuple(itertools.product(("process", "answer_loss"), (6, 12)))
BUDGET = ("epochs", "updates", "batch_size", "prompt_tokens_padded", "active_prompt_tokens_per_epoch",
          "training_examples", "generated_tokens", "parameters", "trainable")


def compare(first, second, names):
    a, b = (np.asarray(values).reshape(len(names), -1) for values in (first, second))
    delta = a.sum(axis=1) - b.sum(axis=1)
    scale = 100 / a.shape[1]
    return {"difference_pp": float(delta.mean() * scale),
            "better_tied_worse": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
            "per_program_pp": {"; ".join(name): int(d) * scale for name, d in zip(names, delta, strict=True)}}


def summarize_repairs(data):
    scores = {name: np.asarray(a, dtype=bool) for name, a in data["final"].items()}
    native = scores["native"]
    early = np.asarray(data["native_first"], dtype=bool)
    later = np.asarray(data["native_second"], dtype=bool)
    repaired = np.asarray(data["second_after_first_repair"], dtype=bool)
    return {
        "final_pct": {name: 100 * float(score.mean()) for name, score in scores.items()},
        "rescued_hurt_counts_vs_native": {
            name: [int((score & ~native).sum()), int((native & ~score).sum())]
            for name, score in scores.items() if name != "native"
        },
        "second_pct_before_after_first_repair": [100 * float(later.mean()), 100 * float(repaired.mean())],
        "native_first_wrong_rows": int((~early).sum()),
        "correct_second_pct_if_native_first_correct": 100 * float(later[early].mean()) if early.any() else None,
        "correct_second_after_first_repair_pct_if_native_first_wrong": (
            100 * float(repaired[~early].mean()) if (~early).any() else None
        ),
        "native_final_correctness_disagreements": data["native_final_correctness_disagreements"],
    }


def errors_by_terminal_operation(rows, repairs):
    terminal = np.asarray([names[-1] for _, names, _ in rows])
    scores = {name: np.asarray(values, dtype=bool) for name, values in repairs["final"].items()}
    output = {}
    for operation in sorted(set(terminal)):
        selected = terminal == operation
        output[operation] = {"rows": int(selected.sum()),
                             "native_errors": int((selected & ~scores["native"]).sum()),
                             "errors_after_both_repairs": int((selected & ~scores["both"]).sum())}
    return output


def strings_control():
    result = {}
    for seed in (501, 502):
        pairs = {w: make_coupled_data(seed, w) for w in (6, 12)}
        assert pairs[6][1] == pairs[12][1]
        rows = pairs[6][1][SPLIT]
        n_inputs = len(pairs[6][2]["heldout_inputs"])
        runs = {w: json.loads((ROOT.parent / "coupled" / f"qwen_process_{w}_{seed}.json").read_text())
                for w in (6, 12)}
        for w, run in runs.items():
            assert run["dataset"] == json.loads(json.dumps(pairs[w][2]))
        assert all(runs[6][key] == runs[12][key] for key in (*BUDGET, "labels_per_epoch"))
        metrics = {w: run["metrics"]["1"][SPLIT] for w, run in runs.items()}
        names = [row[1] for row in rows[::n_inputs]]
        result[str(seed)] = {
            "state_pct": {str(w): [100 * a for a in v["state_accuracy"]] for w, v in metrics.items()},
            "wider_minus_narrower": compare(metrics[12]["correct_final"], metrics[6]["correct_final"], names),
        }
    return result


def main():
    summary = {}
    for seed in (601, 602):
        pairs = {width: make_list_data(seed, width) for width in (6, 12)}
        training, tests, metadata = pairs[6]
        assert tests == pairs[12][1]
        assert training["diffuse"][-1728:] == pairs[12][0]["diffuse"][-1728:]
        n_inputs = len(metadata["heldout_inputs"])
        rows = tests[SPLIT]
        names = [row[1] for row in rows[::n_inputs]]
        assert len(names) == metadata["test_programs"] and len(rows) == n_inputs * len(names)
        lookup_masks = {}
        for width, (data, _, _) in pairs.items():
            observed = {(op, source) for x, ops, states in data["diffuse"]
                        for op, source in zip(ops, (x, *states[:-1]), strict=True)}
            lookup_masks[width] = np.asarray([
                [(op, source) in observed for op, source in zip(ops, (x, *states[:-1]), strict=True)]
                for x, ops, states in rows
            ])
        novel_second = ~(lookup_masks[6][:, 1] | lookup_masks[12][:, 1])
        runs = {(mode, width): json.loads((ROOT / f"qwen_{mode}_{width}_{seed}.json").read_text())
                for mode, width in CONFIGURATIONS}
        reference = runs["process", 12]
        for (mode, width), run in runs.items():
            assert run["dataset"] == pairs[width][2]
            assert all(run[key] == reference[key] for key in BUDGET)
            assert run["updates"] == 2160 and run["training_examples"] == 17280
            assert run["labels_per_epoch"] == (290304 if mode == "process" else 103680)
        output = {"budget": {key: reference[key] for key in BUDGET}, "test_rows": len(rows),
                  "test_programs": len(names), "common_novel_second_rows": int(novel_second.sum()),
                  "exact_transition_seen_pct": {str(w): (100 * m.mean(axis=0)).tolist()
                                               for w, m in lookup_masks.items()},
                  "checkpoints": {}}
        for epoch in CHECKPOINTS:
            endpoints, finals, repairs = {}, {}, {}
            for (mode, width), run in runs.items():
                metric = run["metrics"][epoch]
                key = f"{mode}/{width}"
                final = np.asarray(metric[SPLIT]["correct_final"], dtype=bool)
                finals[key] = final
                endpoints[key] = {
                    "state_pct": {split: [100 * x for x in v["state_accuracy"]] for split, v in metric.items()},
                    "final_pct_with_unseen_second_transition": 100 * float(final[novel_second].mean()),
                }
                if mode == "process":
                    data = run["state_repairs"][epoch]
                    repairs[str(width)] = summarize_repairs(data)
                    repairs[str(width)]["terminal_operations"] = errors_by_terminal_operation(rows, data)
                    native_second = np.asarray(data["native_second"], dtype=bool)
                    endpoints[key]["second_pct_with_unseen_second_transition"] = 100 * float(
                        native_second[novel_second].mean())
            contrasts = (("process/12", "process/6"), ("answer_loss/12", "answer_loss/6"),
                         ("process/6", "answer_loss/6"), ("process/12", "answer_loss/12"))
            paired = {f"{a} - {b}": compare(finals[a], finals[b], names) for a, b in contrasts}
            interaction = (finals["process/12"].mean() - finals["process/6"].mean()
                           - finals["answer_loss/12"].mean() + finals["answer_loss/6"].mean())
            paired["coverage_by_supervision_pp"] = 100 * float(interaction)
            gaps = {name: repairs["12"]["final_pct"][name] - repairs["6"]["final_pct"][name]
                    for name in repairs["12"]["final_pct"]}
            output["checkpoints"][epoch] = {"endpoints": endpoints, "paired": paired, "repairs": repairs,
                                           "repair_condition_coverage_gaps_pp": gaps}
            print(seed, epoch, {k: round(v["state_pct"][SPLIT][-1], 2) for k, v in endpoints.items()},
                  {k: round(v, 2) for k, v in gaps.items()})
        summary[str(seed)] = output
    summary = {"list_worlds": summary, "same_model_string_control": strings_control()}
    (ROOT / "6_2_list_domain_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
