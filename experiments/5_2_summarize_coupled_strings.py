"""Verify matched budgets and summarize the common string-program holdouts."""
import itertools
import json
from pathlib import Path

import numpy as np

from stage_5_1_coupled_strings import make_coupled_data


ROOT = Path("runs/coupled")
SPLIT = "unseen_new_input"
BUDGET = ("updates", "batch_size", "prompt_tokens_padded", "active_prompt_tokens_per_epoch",
          "generated_tokens", "training_examples", "labels_per_epoch", "parameters", "trainable")


def compare(first, second, names, n_inputs):
    delta = (first.sum(axis=1) - second.sum(axis=1)).astype(int)
    return {
        "difference_pp": 100 * float(delta.mean()) / n_inputs,
        "better_tied_worse": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
        "per_program_pp": {"; ".join(name): 100 * int(n) / n_inputs for name, n in zip(names, delta)},
    }


def main():
    result = {}
    for seed in (501, 502):
        pairs = {orbits: make_coupled_data(seed, orbits) for orbits in (6, 12)}
        train, tests, meta = pairs[12]
        assert pairs[6][1] == tests
        rows = tests[SPLIT]
        n_inputs = len(meta["heldout_inputs"])
        names = [row[1] for row in rows[::n_inputs]]
        assert len(rows) == n_inputs * len(names)
        assert sorted(names) == meta["common_test_programs"]
        atomic_inputs = {x for x, ops, _ in train["diffuse"] if len(ops) == 1}
        strictly_new = np.array([x not in atomic_inputs for x, _, _ in rows])
        audit = {"programs": len(names), "shared_test_inputs": n_inputs,
                 "heldout_strings_in_atomic_prompts": sorted(atomic_inputs & set(meta["heldout_inputs"])),
                 "exact_transition_seen_pct": {}}
        for orbits, (training, _, _) in pairs.items():
            observed = {(op, source) for x, ops, states in training["diffuse"]
                        for op, source in zip(ops, (x, *states[:-1]), strict=True)}
            coverage = [[(op, source) in observed
                         for op, source in zip(ops, (x, *states[:-1]), strict=True)]
                        for x, ops, states in rows]
            audit["exact_transition_seen_pct"][str(orbits)] = (100 * np.mean(coverage, axis=0)).tolist()

        world = {"audit": audit}
        for model, widths in (("gemma", (6, 12)), ("qwen", (12,))):
            configurations = list(itertools.product(("process", "final_only"), widths))
            configurations.append(("answer_loss", 12))
            runs = {f"{mode}/{orbits}": json.loads((ROOT / f"{model}_{mode}_{orbits}_{seed}.json").read_text())
                    for mode, orbits in configurations}
            reference = runs[f"process/{widths[-1]}"]
            predictions, endpoints = {}, {}
            for mode, orbits in configurations:
                key = f"{mode}/{orbits}"
                run = runs[key]
                assert run["dataset"] == json.loads(json.dumps(pairs[orbits][2])), (model, seed, key)
                assert all(run[field] == reference[field] for field in BUDGET
                           if mode != "answer_loss" or field != "labels_per_epoch"), (model, seed, key)
                assert run["epochs"] == 1 and run["updates"] == 459
                metric = run["metrics"]["1"]
                final = np.array(metric[SPLIT]["correct_final"])
                predictions[key] = final.reshape(-1, n_inputs)
                endpoint = {
                    "accuracy_by_step_pct": {split: [100 * x for x in v["state_accuracy"]]
                                             for split, v in metric.items()},
                    "strictly_new_final_pct": 100 * float(final[strictly_new].mean()),
                    "trace_pct": 100 * metric[SPLIT]["trace_accuracy"],
                    "both_filler_blocks_pct": 100 * metric[SPLIT]["both_filler_blocks"],
                }
                if mode == "process":
                    intervention = dict(run["second_state_intervention"])
                    assert intervention["split"] == SPLIT
                    indices = np.random.default_rng(47602).choice(len(final), intervention["rows"], replace=False)
                    intervention["ordinary_on_same_rows"] = float(final[indices].mean())
                    endpoint["intervention"] = intervention
                endpoints[key] = endpoint
            contrasts = [(f"process/{w}", f"final_only/{w}") for w in widths]
            if len(widths) == 2:
                contrasts.extend((f"{mode}/12", f"{mode}/6") for mode in ("process", "final_only"))
            contrasts.append(("process/12", "answer_loss/12"))
            paired = {f"{a} - {b}": compare(predictions[a], predictions[b], names, n_inputs)
                      for a, b in contrasts}
            if len(widths) == 2:
                paired["coverage_by_supervision"] = compare(
                    predictions["process/12"].astype(int) + predictions["final_only/6"],
                    predictions["process/6"].astype(int) + predictions["final_only/12"], names, n_inputs)
            world[model] = {"endpoints": endpoints, "paired": paired,
                            "matched_budget": {field: reference[field] for field in BUDGET}}
            if model == "gemma":
                longer = json.loads((ROOT / f"gemma_answer_loss_12_{seed}_4epochs.json").read_text())
                assert longer["epochs"] == 4 and longer["updates"] == 4 * reference["updates"]
                baseline = runs["answer_loss/12"]
                assert longer["dataset"] == baseline["dataset"]
                assert all(longer[field] == baseline[field] for field in BUDGET if field != "updates")
                last = longer["metrics"]["4"]
                final = np.array(last[SPLIT]["correct_final"]).reshape(-1, n_inputs)
                world[model]["longer_answer_loss"] = {
                    "first_epoch_metrics_identical": longer["metrics"]["1"] == baseline["metrics"]["1"],
                    "last_final_pct": {split: 100 * d["state_accuracy"][-1] for split, d in last.items()
                                       if split.startswith(("unseen", "seen"))},
                    "one_epoch_process_minus_four_epoch_answer_loss": compare(
                        predictions["process/12"], final, names, n_inputs),
                }
                process = json.loads((ROOT / f"gemma_process_12_{seed}_4epochs.json").read_text())
                assert process["epochs"] == 4 and process["updates"] == longer["updates"]
                assert process["dataset"] == longer["dataset"]
                assert all(process[field] == longer[field] for field in BUDGET if field != "labels_per_epoch")
                metric = process["metrics"]["4"]
                process_final = np.array(metric[SPLIT]["correct_final"]).reshape(-1, n_inputs)
                world[model]["four_epoch_comparison"] = {
                    "process_first_epoch_metrics_identical": process["metrics"]["1"] == reference["metrics"]["1"],
                    "process_final_pct": {split: 100 * d["state_accuracy"][-1] for split, d in metric.items()
                                          if split.startswith(("unseen", "seen"))},
                    "process_minus_answer_loss": compare(process_final, final, names, n_inputs),
                }
            print(seed, model, {k: [round(x, 2) for x in v["accuracy_by_step_pct"][SPLIT]]
                                for k, v in endpoints.items()})
            print({k: round(v["difference_pp"], 2) for k, v in paired.items()})
        result[str(seed)] = world
    (ROOT / "5_2_coupled_summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
