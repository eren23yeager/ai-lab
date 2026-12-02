"""Rebuild the ICML replication decisions in an extracted supplement."""

from importlib import import_module
import json

from stage_6_1_list_programs import inputs_by_support, make_list_data
from stage_9_2_terminal_intervention import SPLIT, fingerprint, pair_plan


study = import_module("12_2_audit_icml_replication")
gemma_848 = import_module("12_4_summarize_gemma_848")
revision = import_module("14_1_analyze_icml_revision")
tables = import_module("14_2_render_icml_revision_tables")
training_fit = import_module("14_5_summarize_gemma_848_training_fit")


def verify_design(manifest):
    frozen_pairs = [(v["phase"], v["model"], v["split"], v["offset"], v["order"], v["gpu"])
                    for v in manifest.values()]
    assert tuple(frozen_pairs) == study.PAIRS
    for name, spec in manifest.items():
        assert name == f"{spec['model']}_{spec['split']}_{spec['order']}"
        for width in study.WIDTHS:
            train, tests, data = make_list_data(spec["split"], width, spec["offset"])
            rows = train["diffuse"]
            assert len(rows) == 17280 and len(rows) // 32 == 540
            assert sum(6 * len(program) for _, program, _ in rows) == 290304
            assert not ({value for value, _, _ in rows} & set(data["heldout_inputs"]))
            assert fingerprint(rows) == spec["train_sha256"][str(width)]
            assert {k: fingerprint(v) for k, v in tests.items()} == spec["test_sha256"]
            assert {k: len(v) for k, v in tests.items()} == spec["test_rows"]
        narrow = make_list_data(spec["split"], 6, spec["offset"])[0]["diffuse"]
        assert narrow[-1728:] == rows[-1728:]
        plan = pair_plan(tests[SPLIT], narrow, rows, spec["split"], True)
        assert plan["pair_sha256"] == spec["pair_sha256"] and len(plan["pairs"]) == spec["pairs"]

    historical = ((601, 0), (602, 0), (825, 3), (848, 3), (714, 0), (719, 0))
    past_holdout = {x for split, _ in historical for x in inputs_by_support(split)[2]}
    past_training = {x for split, _ in historical for support in inputs_by_support(split)[:2] for x in support}
    past_programs = {ops for split, offset in historical
                     for _, ops, _ in make_list_data(split, 6, offset)[1][SPLIT]}
    candidates = (split for split in range(1101, 1144) if not (past_holdout & set(inputs_by_support(split)[2])))
    assert next(candidates) == 1143
    assert len(past_training & set(inputs_by_support(1143)[2])) == 48
    new_programs = {ops for _, ops, _ in make_list_data(1143, 6)[1][SPLIT]}
    assert len(new_programs) == 82 and new_programs <= past_programs


def main():
    assert study.GPUS == ("reference-device-a", "reference-device-b"), "Run in the anonymous supplement."
    manifest = json.loads(study.MANIFEST.read_text())
    verify_design(manifest)
    selected = json.loads((study.ROOT / "12_3_extension_selection.json").read_text())
    selection = study.select_extensions(manifest)
    assert json.loads(json.dumps(selection)) == selected
    path = study.ROOT / "12_3_results.json"
    expected = path.read_bytes()
    result = study.summarize_results(manifest, selection)
    assert path.read_bytes() == expected, "Rebuilt ICML summary differs from the archived results."
    print(result)
    followup = json.dumps(gemma_848.rebuild(), indent=2) + "\n"
    assert followup == gemma_848.OUTPUT.read_text(), "Rebuilt Gemma 848 follow-up differs from the archived results."
    print("Matched the post hoc Gemma 848 run and paired epoch contrast.")
    revised = revision.rebuild()
    assert (json.dumps(revised, indent=2) + "\n").encode() == tables.SUMMARY.read_bytes(), \
        "Rebuilt post hoc diagnostics differ from the archived results."
    fit = training_fit.rebuild()
    assert json.dumps(fit, indent=2) + "\n" == training_fit.OUTPUT.read_text(), \
        "Rebuilt full training-orbit fit differs from the archived results."
    assert tables.render(revised, json.loads(expected), fit).encode() == tables.OUTPUT.read_bytes(), \
        "Rebuilt manuscript table rows differ from the archived LaTeX."
    print("Matched the post hoc second-state, repair-count, orbit, and full training-orbit fit audits and the LaTeX table rows.")


if __name__ == "__main__":
    main()
