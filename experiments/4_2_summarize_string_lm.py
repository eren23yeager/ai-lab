"""Check matched budgets and report program-level contrasts."""
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from stage_4_1_string_programs import make_data


ROOT = Path("runs/open_model")
SPLITS = ("unseen", "unseen_new_input", "seen_training_input", "seen_new_input")
MODEL_SHA256 = "3d4ef8d71c14db7e448a09ebe891cfb6bf32c57a9b44499ae0d1c098e48516b6"
TOKENIZER_SHA256 = "4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795"


def load(seed, condition, support):
    return json.loads((ROOT / f"4_1_{condition}_{support}_{seed}.json").read_text())


def majority_baseline(training, test):
    by_op = defaultdict(Counter)
    for _, names, states in training:
        if len(names) == 3:
            by_op[names[-1]][states[-1]] += 1
    modal = {name: min(counts, key=lambda value: (-counts[value], value)) for name, counts in by_op.items()}
    return 100 * np.mean([modal[names[-1]] == states[-1] for _, names, states in test])


def lookup_coverage(training, test):
    observations = {}
    for initial, names, states in training:
        for name, x, y in zip(names, (initial, *states[:-1]), states, strict=True):
            previous = observations.setdefault((name, x), y)
            assert previous == y
    supported = []
    for initial, names, states in test:
        known = all((name, x) in observations
                    for name, x in zip(names, (initial, *states[:-1]), strict=True))
        supported.append(known)
    return 100 * float(np.mean(supported))


def paired_effect(process, control, metadata, split):
    per_program_inputs = len(metadata["heldout_inputs"] if split == "unseen_new_input"
                             else metadata["train_inputs"])
    p, c = (np.array(data[split]["correct_final"]).reshape(-1, per_program_inputs)
            for data in (process, control))
    delta = 100 * (p.mean(axis=1) - c.mean(axis=1))
    return {
        "difference_pp": float(delta.mean()), "better": int((delta > 0).sum()),
        "ties": int((delta == 0).sum()), "worse": int((delta < 0).sum()),
        "per_program_pp": delta.tolist(),
    }


def main():
    result = {}
    exposure = []
    for seed, orbits in ((401, 4), (402, 4), (403, 12), (404, 12)):
        training, evaluation, meta = make_data(seed, orbits)
        runs = {(condition, support): load(seed, condition, support)
                for condition, support in itertools.product(("process", "input_aux"), ("block", "diffuse"))}
        for key in ("updates", "batch_size", "prompt_tokens_padded", "active_prompt_tokens_per_epoch",
                    "generated_tokens", "training_examples", "labels_per_epoch", "parameters", "trainable"):
            assert len({r[key] for r in runs.values()}) == 1, (seed, key)
        for run in runs.values():
            assert all(run["dataset"][name] == meta[name]
                       for name in ("train_inputs", "heldout_inputs", "local_transition_tv",
                                    "common_unseen_classes", "common_seen_programs"))
        reference = next(iter(runs.values()))
        exposure.append((reference["updates"], reference["batch_size"], reference["prompt_tokens_padded"],
                         reference["generated_tokens"], reference["epochs"] * reference["labels_per_epoch"]))
        endpoint = {key: run["metrics"][str(run["epochs"])] for key, run in runs.items()}
        output = {"input_orbits": orbits, "dataset": meta, "accuracy_pct": {},
                  "per_program": {}, "majority_by_last_op_pct": {}, "lookup_coverage_pct": {},
                  "second_state_intervention": {}}
        for (condition, support), end in endpoint.items():
            output["accuracy_pct"][f"{condition}/{support}"] = {
                name: [100 * x for x in values["state_accuracy"]] for name, values in end.items()
            }
            if "second_state_intervention" in runs[condition, support]:
                intervention = dict(runs[condition, support]["second_state_intervention"])
                split = "unseen" if seed == 402 else "unseen_new_input"
                ordinary = np.array(end[split]["correct_final"])
                selected = np.random.default_rng(47602).choice(
                    len(ordinary), intervention["rows"], replace=False
                )
                intervention["split"] = split
                intervention["ordinary_on_same_rows"] = float(ordinary[selected].mean())
                output["second_state_intervention"][support] = intervention
        for split in SPLITS:
            output["majority_by_last_op_pct"][split] = majority_baseline(training["block"], evaluation[split])
            assert np.isclose(output["majority_by_last_op_pct"][split],
                              majority_baseline(training["diffuse"], evaluation[split]))
        for support in ("block", "diffuse"):
            for split in ("unseen", "unseen_new_input"):
                output["per_program"][f"{support}/{split}"] = paired_effect(
                    endpoint["process", support], endpoint["input_aux", support], meta, split)
                output["lookup_coverage_pct"][f"{support}/{split}"] = lookup_coverage(
                    training[support], evaluation[split])
        result[str(seed)] = output
    assert len(set(exposure)) == 1
    summary = {
        "model_sha256": MODEL_SHA256, "tokenizer_sha256": TOKENIZER_SHA256,
        "matched_budget": dict(zip(("updates", "batch", "padded_prompt_tokens", "answer_tokens",
                                   "total_supervised_tokens"), exposure[0])),
        "seeds": result,
    }
    (ROOT / "4_string_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for seed, output in result.items():
        for key, v in output["accuracy_pct"].items():
            print(seed, key, [round(v[split][-1], 3) for split in SPLITS])
        print("heuristics", output["majority_by_last_op_pct"])
        print("process benefit", [(key, round(x["difference_pp"], 3), x["better"], x["ties"], x["worse"])
                                  for key, x in output["per_program"].items()])


if __name__ == "__main__":
    main()
