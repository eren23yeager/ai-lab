"""Freeze and audit the prespecified ICML list replications."""
import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np

from stage_6_1_list_programs import make_list_data
from stage_9_2_terminal_intervention import CONDITIONS, SPLIT, coverage, fingerprint, pair_plan


ROOT = Path("runs/icml_replication")
MANIFEST = ROOT / "12_2_manifest.json"
MODELS = {"gemma": "/mnt/data/models/gemma-3-1b-it", "qwen": ".cache/qwen3_06b"}
GPUS = ("11e3e573-d028-41f7-5f02-5d655db5971a", "ed99edec-59db-f094-1d4e-cb4f654f0880")
PAIRS = (
    ("A", "gemma", 602, 0, 44202, 0), ("A", "gemma", 602, 0, 54202, 0),
    ("A", "gemma", 848, 3, 44448, 1), ("A", "gemma", 848, 3, 54448, 1),
    ("B", "qwen", 1143, 0, 44743, 0), ("B", "qwen", 1143, 0, 54743, 0),
    ("B", "gemma", 1143, 0, 44743, 1), ("B", "gemma", 1143, 0, 54743, 1),
)
WIDTHS = (6, 12)


def freeze():
    from transformers import AutoTokenizer

    trainer = import_module("4_1_train_string_lm")
    tokenizers = {label: AutoTokenizer.from_pretrained(path, local_files_only=True) for label, path in MODELS.items()}
    manifest = {}
    for phase, model, split, offset, order, gpu in PAIRS:
        designs = {w: make_list_data(split, w, offset) for w in WIDTHS}
        tests = designs[6][1]
        assert tests == designs[12][1]
        rows = {w: v[0]["diffuse"] for w, v in designs.items()}
        assert rows[6][-1728:] == rows[12][-1728:]
        plan = pair_plan(tests[SPLIT], rows[6], rows[12], split, True)
        budgets = []
        for w in WIDTHS:
            formatted = {k: trainer.format_rows(v, tokenizers[model], character_inputs=True)
                         for k, v in {**tests, "training": rows[w]}.items()}
            budgets.append((max(len(p) for q in formatted.values() for p in q[0]),
                            sum(map(len, formatted["training"][0])), sum(map(sum, formatted["training"][-1]))))
        assert budgets[0] == budgets[1] and budgets[0][-1] == 290304
        manifest[f"{model}_{split}_{order}"] = {
            "phase": phase, "model": model, "split": split, "offset": offset, "order": order, "gpu": gpu,
            "train_sha256": {w: fingerprint(v) for w, v in rows.items()},
            "test_sha256": {k: fingerprint(v) for k, v in tests.items()},
            "test_rows": {k: len(v) for k, v in tests.items()},
            "prompt_tokens_padded": budgets[0][0], "active_prompt_tokens_per_epoch": budgets[0][1],
            "pair_sha256": plan["pair_sha256"], "pairs": len(plan["pairs"]),
        }
    with MANIFEST.open("x") as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")


def base_path(name, width, epochs):
    return ROOT / name / f"width_{width}_epochs_{epochs}"


def audit(name, spec, width, epochs):
    path = base_path(name, width, epochs)
    assert path.with_suffix(".exit").read_text().strip() == "0", path
    assert path.with_suffix(".log").read_text().splitlines()[-1].startswith(f"done {spec['split']} diffuse process "), path
    run = json.loads(path.with_suffix(".json").read_text())
    expected = {
        "model": MODELS[spec["model"]], "order_seed": spec["order"], "gpu_uuid": GPUS[spec["gpu"]],
        "list_program_offset": spec["offset"], "epochs": epochs, "updates": 540 * epochs,
        "training_examples": 17280, "labels_per_epoch": 290304, "batch_size": 32, "generated_tokens": 18,
        "supervision": "process", "support": "diffuse", "fixed_prefix_tokens": 0,
        "prompt_tokens_padded": spec["prompt_tokens_padded"],
        "active_prompt_tokens_per_epoch": spec["active_prompt_tokens_per_epoch"],
        "ordered_training_rows_sha256": spec["train_sha256"][str(width)],
        "ordered_test_rows_sha256": spec["test_sha256"],
    }
    for key, value in expected.items():
        assert run[key] == value, (path, key, run[key], value)
    assert run["dataset"]["seed"] == spec["split"] and run["dataset"]["train_orbits"] == width, path
    checkpoints = ["1", "4"] if epochs == 4 else ["1", "4", "8"]
    assert list(run["metrics"]) == list(run["state_repairs"]) == checkpoints, path
    if epochs == 8:
        assert run["checkpoint_updates"] == {e: 540 * int(e) for e in checkpoints}, path
    for epoch in checkpoints:
        for key, n in spec["test_rows"].items():
            assert len(run["metrics"][epoch][key]["correct_final"]) == n, (path, epoch, key)
        repairs = run["state_repairs"][epoch]
        assert set(repairs["final"]) == {"native", "first", "second", "both"}, path
        assert all(len(v) == spec["test_rows"][SPLIT] for v in (*repairs["final"].values(),
                   repairs["native_first"], repairs["native_second"], repairs["second_after_first_repair"])), path
    interventions = [run["terminal_intervention"], *run.get("earlier_terminal_interventions", {}).values()]
    assert len(interventions) == (1 if epochs == 4 else 2), path
    for result in interventions:
        assert fingerprint(result["pairs"]) == result["pair_sha256"] == spec["pair_sha256"], path
        assert result["evaluation_rows"] == spec["pairs"] * len(CONDITIONS) and result["tokens_per_prediction"] == 6, path
        assert result["predictions"].keys() == CONDITIONS.keys(), path
        assert all(len(v) == spec["pairs"] and all(len(x) == 6 for x in v) for v in result["predictions"].values()), path
    return run


def fit(run, epoch):
    return 100 * float(np.mean(run["metrics"][epoch]["seen_training_input"]["correct_final"]))


def select_extensions(manifest):
    # The decision reads only row-level fitted-check outcomes after schema validation.
    fits = {name: {w: fit(audit(name, spec, w, 4), "4") for w in WIDTHS} for name, spec in manifest.items()}
    eligible = [name for name, values in fits.items() if min(values.values()) < 95]
    return {"threshold_pct": 95, "seen_fit_pct": fits, "eligible": eligible, "selected": eligible[:2]}


def summarize_pair(name, spec, epochs):
    runs = {w: audit(name, spec, w, epochs) for w in WIDTHS}
    assert all(runs[6][k] == runs[12][k] for k in ("parameters", "trainable", "torch")), name
    train, tests, metadata = make_list_data(spec["split"], 6, spec["offset"])
    wide, _, _ = make_list_data(spec["split"], 12, spec["offset"])
    rows = tests[SPLIT]
    n = len(metadata["heldout_inputs"])
    narrow_keys, wide_keys = [coverage.observed_transitions(a["diffuse"]) for a in (train, wide)]
    union = narrow_keys | wide_keys
    novel_second = np.array([(ops[1], states[0]) not in union for _, ops, states in rows]).reshape(-1, n)
    draws = np.random.default_rng(85200 + spec["split"]).integers(len(rows) // n, size=(10000, len(rows) // n))
    plan = pair_plan(rows, train["diffuse"], wide["diffuse"], spec["split"], True)
    final = str(epochs)
    gold = {w: np.asarray(r["state_repairs"][final]["final"]["both"], dtype=int) for w, r in runs.items()}
    keys = [(ops[-1], states[1]) for _, ops, states in rows]
    left, right = (np.array([key in seen for key in keys]) for seen in (narrow_keys, wide_keys))
    assert np.all(~left | right)
    exposure = {k: {"rows": int(mask.sum()), "gap_pp": 100 * float((gold[12] - gold[6])[mask].mean())}
                for k, mask in {"neither_seen": ~right, "both_seen": left, "wide_only_seen": right & ~left}.items()}
    summarize = import_module("9_3_summarize_terminal_intervention").summarize
    interventions = {w: r["terminal_intervention"]["predictions"] for w, r in runs.items()}
    return {
        **spec, "epochs": epochs, "elapsed_s": {w: r["elapsed_s"] for w, r in runs.items()},
        "checkpoints": {e: coverage.endpoint(runs, e, novel_second, n, draws) for e in runs[6]["metrics"]},
        "fit_pct": {e: {w: fit(r, e) for w, r in runs.items()} for e in runs[6]["metrics"]},
        "gold_prefix_exposure": exposure,
        "terminal_intervention": summarize(spec["split"], rows, plan, interventions),
    }


def summarize_results(manifest, selection):
    primary = {name: summarize_pair(name, spec, 4) for name, spec in manifest.items()}
    extended = {name: summarize_pair(name, manifest[name], 8) for name in selection["selected"]}
    phases = {}
    for phase, group in (("A", "split"), ("B", "model")):
        reductions = {}
        for row in primary.values():
            if row["phase"] == phase:
                reductions.setdefault(row[group], []).append(row["checkpoints"]["4"]["all"]["gap_reduction_pp"])
        positive = sum(v > 0 for values in reductions.values() for v in values)
        means = {key: sum(values) / len(values) for key, values in reductions.items()}
        phases[phase] = {"positive_pairs": positive, "means_pp": means,
                         "criterion_met": positive >= 3 and all(v > 0 for v in means.values())}
    output = {"primary": primary, "extension_selection": selection, "extended": extended, "phase_decisions": phases}
    (ROOT / "12_3_results.json").write_text(json.dumps(output, indent=2) + "\n")
    return phases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", required=True)
    parser.parse_args()
    freeze()
