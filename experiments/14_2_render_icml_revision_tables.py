"""Render the manuscript's revision table rows from audited CPU summaries."""

import json
from pathlib import Path


OUTPUT = Path("runs/icml_revision/revision_tables.tex")
SUMMARY = OUTPUT.with_name("14_1_revision_results.json")
PRIMARY = Path("runs/icml_replication/12_3_results.json")
TRAINING_FIT = OUTPUT.parent / "gemma_848_fit/14_5_training_fit_results.json"
MIDDLE_LABELS = ("Reverse", "Sort", "Keep positive", "Keep negative", "Keep even", "Keep odd")
TERMINAL_LABELS = ("Prefix sum", "Prefix subtraction", "Prefix max", "Prefix min", "Take first two", "Drop first two")


def tex_row(*cells):
    return " & ".join(map(str, cells)) + r" \\"


def pp(value):
    return f"${value:+.2f}$" if value else "0.00"


def interval(values):
    return f"$[{values[0]:.2f}, {values[1]:.2f}]$"


def identity(pair):
    return pair["split"], pair["model"].title(), pair["order"]


def replication_row(pair, direct):
    epoch = str(pair["epochs"])
    split, model, order = identity(pair)
    stats = pair["checkpoints"][epoch]["all"]
    gaps = stats["wide_minus_narrow_pp"]
    r = stats["gap_reduction_pp"]
    ci = interval(stats["program_bootstrap_95pct"]["gap_reduction"])
    checkpoint = model if epoch == "4" else f"{model} (8 ep.)"
    return tex_row(split, checkpoint, order, pp(gaps["second_state"]), direct, pp(gaps["native"]),
                   pp(gaps["second"]), pp(gaps["both"]), f"{r:.2f} {ci}")


def accuracy_cells(entry):
    narrow, wide = entry["accuracy_narrow_wide_pct"]
    return f'{entry["rows"]:,}', f"{narrow:.2f}", f"{wide:.2f}", pp(entry["gap_pp"]), interval(entry["program_bootstrap_95pct"])


def operator_rows(pairs):
    rows = []
    for pair in pairs:
        if rows:
            rows.append(r"\addlinespace")
        for i, (label, entry) in enumerate(zip(MIDDLE_LABELS, pair["fixed_unseen_by_second_operator"].values(), strict=True)):
            name = f'{pair["model"].title()} {pair["split"]}/{pair["order"]}' if i == 0 else ""
            if entry["rows"]:
                narrow, wide = entry["accuracy_narrow_wide_pct"]
                rows.append(tex_row(name, label, f'{entry["rows"]:,}', f"{narrow:.2f}", f"{wide:.2f}",
                                    entry["net_correct"], pp(entry["contribution_pp"])))
            else:
                rows.append(tex_row(name, label, "0", r"\multicolumn{4}{c}{No examples}"))
    return rows


def fit_rows(fit):
    arms = fit["arms"]
    rows = []
    for op, label in zip(arms["6"]["4"]["seen_training_input"], TERMINAL_LABELS, strict=True):
        values = [[arms[w][epoch][scope][op] for epoch in ("4", "8") for w in ("6", "12")]
                  for scope in ("seen_training_input", "heldout_both_states")]
        rows.append(tex_row(label, *(cell for v in values
                                    for cell in (f'{v[0]["rows"]:,}', *(f'{e["rows"] - e["correct"]:,}' for e in v)))))
    return rows


def training_fit_rows(fit):
    checkpoints = fit["checkpoints"]
    groups = (("Shared", "Narrow", "6", "shared"),
              ("Shared", "Wide", "12", "shared"),
              ("Wide only", "Wide", "12", "wide_only"))
    rows = []
    for scope, arm, width, key in groups:
        epoch4, epoch8 = (checkpoints[e][width][key] for e in ("4", "8"))
        assert epoch4["rows"] == epoch8["rows"]
        scores = [f'{stat["accuracy_pct"]:.2f} ({stat["correct"]:,})' for stat in (epoch4, epoch8)]
        rows.append(tex_row(scope, arm, f'{epoch4["rows"]:,}', *scores))
    return rows


def render(result, frozen, training_fit):
    pairs = result["pairs"]
    tables = {
        "RevisionMainRows": [replication_row(frozen["primary"][name], pp(pair["direct_second_state"]["all"]["gap_pp"]))
                             for name, pair in pairs.items()]
                            + [r"\midrule", *(replication_row(pair, "---") for pair in frozen["extended"].values())],
        "RevisionDirectRows": [tex_row(*identity(pair), *(cell for score in pair["direct_second_state"].values()
                                                         for cell in accuracy_cells(score))) for pair in pairs.values()],
        "RevisionRepairRows": [tex_row(*identity(pair), f'{pair["direct_second_state"]["all"]["rows"]:,}',
                                      *(arm[key] for arm in pair["repair_counts_narrow_wide"]
                                        for key in ("native_second_errors", "final_rescued", "final_hurt")),
                                      f'{pair["prespecified_repair_pp"]:.2f}') for pair in pairs.values()],
        "RevisionOperatorA": operator_rows(list(pairs.values())[:4]),
        "RevisionOperatorB": operator_rows(list(pairs.values())[4:]),
        "RevisionOrbitRows": [tex_row(*identity(pair), *(f'{pp(orbit["fixed_unseen"]["gap_pp"])} / '
                                                        f'{pp(orbit["fixed_unseen_leave_one_out"]["gap_pp"])}'
                                                        for orbit in pair["heldout_input_orbits"]))
                              for pair in pairs.values()],
        "RevisionOrbitKeys": [tex_row(rf"\multicolumn{{3}}{{l}}{{{split}}}", *(f'$({",".join(map(str, values))})$' for values in multisets))
                              for split, multisets in {
                                  p["split"]: [o["multiset"] for o in p["heldout_input_orbits"]] for p in pairs.values()
                              }.items()],
        "RevisionFitRows": fit_rows(result["gemma_848_fit"]),
        "RevisionTrainingFitRows": training_fit_rows(training_fit),
    }
    return "% Generated by 14_2_render_icml_revision_tables.py.\n" + "".join(
        "\\newcommand{\\" + name + "}{%\n" + "\n".join(rows) + "\n}\n"
        for name, rows in tables.items()
    )


if __name__ == "__main__":
    OUTPUT.write_text(render(json.loads(SUMMARY.read_text()), json.loads(PRIMARY.read_text()),
                             json.loads(TRAINING_FIT.read_text())))
