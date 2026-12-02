"""Audit the approved Gemma 848 reruns and summarize fit across training multisets."""

from importlib import import_module
import json
from pathlib import Path


study = import_module("12_2_audit_icml_replication")
revision = import_module("14_1_analyze_icml_revision")
ROOT = Path("runs/icml_revision/gemma_848_fit")
RUNS = ROOT / "attempt_1"
OUTPUT = ROOT / "14_5_training_fit_results.json"
PAIR = "gemma_848_44448"


def expected_orbits(spec, width):
    train, tests, meta = study.make_list_data(spec["split"], width, spec["offset"])
    inputs = meta["train_inputs"]
    compound = [row for row in dict.fromkeys(train["diffuse"]) if len(row[1]) == 3]
    orbits = {}
    for start in range(0, len(inputs), 12):
        group = set(inputs[start:start + 12])
        row_key = "".join(sorted(inputs[start]))
        assert len(group) == 12 and {"".join(sorted(x)) for x in group} == {row_key}
        rows = [row for row in compound if row[0] in group]
        assert len(rows) == 1296 and len({row[1] for row in rows}) == 108
        orbits[row_key] = rows
    assert len(orbits) == width
    first = next(iter(orbits))
    assert orbits[first] == tests["seen_training_input"]
    return orbits


def read_arm(spec, width, gpu):
    assert (RUNS / f"width_{width}.exit").read_text().strip() == "0", width
    archived = study.audit(PAIR, {**spec, "gpu": gpu}, width, 8)
    arm = json.loads((RUNS / f"width_{width}.json").read_text())
    assert arm.keys() - {"training_orbit_fit"} == archived.keys(), width
    for field in archived.keys() - {"elapsed_s", "peak_memory_gib"}:
        assert arm[field] == archived[field], (width, field)
    assert arm["training_orbit_fit"].keys() == {"4", "8"}, width
    return arm


def summarize_group(orbits):
    seen = list(orbits)
    operators = seen[0]["by_terminal_operator"]
    aggregate = {op: {key: sum(orbit["by_terminal_operator"][op][key] for orbit in seen)
                      for key in ("rows", "correct")} for op in operators}
    rows = sum(entry["rows"] for entry in aggregate.values())
    correct = sum(entry["correct"] for entry in aggregate.values())
    return {"rows": rows, "correct": correct, "accuracy_pct": 100 * correct / rows,
            "by_terminal_operator": aggregate}


def rebuild():
    spec = json.loads(study.MANIFEST.read_text())[PAIR]
    expected = {width: expected_orbits(spec, width) for width in study.WIDTHS}
    shared = set(expected[6])
    assert shared < expected[12].keys()
    assert all(expected[6][orbit] == expected[12][orbit] for orbit in shared)
    results = {}
    for width, gpu in zip(study.WIDTHS, (0, 1), strict=True):
        run = read_arm(spec, width, gpu)
        first = next(iter(expected[width]))
        for epoch, fit in run["training_orbit_fit"].items():
            assert fit.keys() == expected[width].keys(), (width, epoch)
            assert fit[first]["correct_final"] == run["metrics"][epoch]["seen_training_input"]["correct_final"]
            orbits = {}
            for orbit, rows in expected[width].items():
                row_hash = study.fingerprint(rows)
                record = fit[orbit]
                assert record["ordered_rows_sha256"] == row_hash, (width, epoch, orbit)
                correct = record["correct_final"]
                assert len(correct) == len(rows) and all(type(ok) is bool for ok in correct)
                orbits[orbit] = {"input_multiset": revision.multiset(orbit), "ordered_rows_sha256": row_hash,
                                 "by_terminal_operator": revision.terminal_fit(rows, correct)}
            entries = {"shared": summarize_group(entry for key, entry in orbits.items() if key in shared)}
            if width == 12:
                entries["wide_only"] = summarize_group(entry for key, entry in orbits.items() if key not in shared)
            results.setdefault(epoch, {})[str(width)] = {**entries, "by_orbit": orbits}
    return {"analysis": "post hoc", "pair": PAIR, "rows_per_orbit": 1296, "checkpoints": results}


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(rebuild(), indent=2) + "\n")
