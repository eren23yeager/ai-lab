"""Join historical paired predictions to ordered test rows and exact training exposures."""
import csv
import hashlib
import json
from collections import Counter
from importlib import import_module
from pathlib import Path

import numpy as np

from stage_6_1_list_programs import make_list_data


coverage = import_module("8_1_analyze_coverage_replication")
OUTPUT = Path("runs/terminal_mechanism")
SPLIT = coverage.SPLIT


def exposures(rows):
    counts = {name: Counter() for name in ("compound_1", "compound_2", "compound_3", "atom")}
    for value, ops, states in rows:
        for stage, (op, source) in enumerate(zip(ops, (value, *states[:-1]), strict=True), 1):
            counts["atom" if len(ops) == 1 else f"compound_{stage}"][op, source] += 1
    return counts


def paired(narrow, wide, mask):
    n = int(mask.sum())
    gains = int((wide & ~narrow & mask).sum())
    losses = int((narrow & ~wide & mask).sum())
    return {
        "rows": n,
        "narrow_pct": 100 * float(narrow[mask].mean()) if n else None,
        "wide_pct": 100 * float(wide[mask].mean()) if n else None,
        "wide_only_correct": gains, "narrow_only_correct": losses,
        "gap_pp": 100 * (gains - losses) / n if n else None,
        "contribution_pp": 100 * (gains - losses) / len(mask),
    }


def audit(seed, offset, original, reference):
    rebuilt = coverage.summarize(seed, offset, original)
    assert json.loads(json.dumps(rebuilt)) == reference
    arms = {width: make_list_data(seed, width, offset) for width in (6, 12)}
    rows = arms[6][1][SPLIT]
    keys = [(ops[-1], states[1]) for _, ops, states in rows]
    counts = {width: exposures(arm[0]["diffuse"]) for width, arm in arms.items()}
    paths = {width: original / f"qwen_process_{width}_{seed}.json" for width in arms}
    repairs = {width: json.loads(path.read_text())["state_repairs"]["4"] for width, path in paths.items()}
    narrow, wide = [np.asarray(repairs[width]["final"]["both"], dtype=bool) for width in arms]
    assert len(narrow) == len(wide) == len(rows)
    fields = {f"{arm}_{name}_exposures": np.array([4 * counter[key] for key in keys])
              for width, arm in ((6, "narrow"), (12, "wide"))
              for name, counter in counts[width].items()}
    fields.update({f"{arm}_compound_exposures": sum(fields[f"{arm}_compound_{i}_exposures"]
                                                   for i in (1, 2, 3)) for arm in ("narrow", "wide")})
    seen = {arm: fields[f"{arm}_compound_exposures"] + fields[f"{arm}_atom_exposures"] > 0
            for arm in ("narrow", "wide")}
    assert not (seen["narrow"] & ~seen["wide"]).any()
    categories = np.select([seen["narrow"], seen["wide"]], ["both_seen", "wide_only_seen"],
                           default="neither_seen")
    terminal = np.array([op for op, _ in keys])
    lengths = np.array([len(state) for _, state in keys])
    all_rows = np.ones(len(rows), dtype=bool)
    groups = {}
    for label, scope in {"all": all_rows, **{k: categories == k for k in sorted(set(categories))}}.items():
        masks = {"all": scope}
        for op in sorted(set(terminal)):
            masks[op] = scope & (terminal == op)
            for length in sorted(set(lengths)):
                masks[f"{op}/length_{length}"] = masks[op] & (lengths == length)
        masks.update({f"length_{length}": scope & (lengths == length) for length in sorted(set(lengths))})
        groups[label] = {}
        for name, mask in masks.items():
            result = paired(narrow, wide, mask)
            result["exposures"] = {key: {"test_rows_with_exposure": int((values[mask] > 0).sum()),
                                         "min": int(values[mask].min()) if mask.any() else None,
                                         "max": int(values[mask].max()) if mask.any() else None}
                                   for key, values in fields.items()}
            groups[label][name] = result

    with (OUTPUT / f"9_1_terminal_rows_{seed}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["index", "input", "program", "first_state", "second_state", "final_state",
                         "terminal_operator", "second_length", "exposure_group", "narrow_correct",
                         "wide_correct", *fields])
        for i, (value, ops, states) in enumerate(rows):
            writer.writerow([i, value, ";".join(ops), *states, terminal[i], lengths[i], categories[i],
                             int(narrow[i]), int(wide[i]), *(values[i] for values in fields.values())])
    return {
        "ordered_test_rows_sha256": reference["ordered_test_rows_sha256"],
        "training_rows_sha256": reference["training_rows_sha256"],
        "historical_json_sha256": {str(w): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for w, p in paths.items()},
        "budget": reference["budget"],
        "groups": groups,
    }


def main():
    OUTPUT.mkdir(exist_ok=True)
    results = {}
    for seed, offset, file in ((602, 0, "8_1_existing_reanalysis"), (848, 3, "8_1_new_coverage")):
        reference = json.loads((coverage.ROOT / f"{file}.json").read_text())[str(seed)]
        original = coverage.ROOT if offset else coverage.ROOT.parent / "list_domain"
        results[seed] = audit(seed, offset, original, reference)
        for group, parts in results[seed]["groups"].items():
            print(seed, group, {k: v for k, v in parts["all"].items() if k != "exposures"})
    (OUTPUT / "9_1_terminal_audit.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
