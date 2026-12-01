"""Plot four-epoch coverage gaps under a common prefix-prefilling protocol."""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("runs/coverage_recheck")
OUTPUT = Path("runs/terminal_mechanism/9_4_figure_1")
CONDITIONS = (
    ("native", "Generated states", "#26384A", "o"),
    ("second", "Correct second state", "#007783", "s"),
    ("both", "Both states correct", "#B95D34", "D"),
)


def main():
    runs = {}
    for name in ("8_1_existing_reanalysis", "8_1_new_coverage"):
        runs.update(json.loads((ROOT / f"{name}.json").read_text()))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(183 / 25.4, 95 / 25.4))
    fig.subplots_adjust(left=0.19, bottom=0.18, right=0.97, top=0.84)
    ax.axvline(0, color="#999999", linewidth=0.8, linestyle="--", zorder=0)
    ax.grid(axis="x", color="#e1e5e9", linewidth=0.7, zorder=0)
    data = []
    for offset, (key, label, color, marker) in zip((-0.22, 0, 0.22), CONDITIONS, strict=True):
        for i, (seed, run) in enumerate(runs.items()):
            end = run["checkpoints"]["4"]["all"]
            narrow, wide = end["narrow_wide_pct"][key]
            gap = end["wide_minus_narrow_pp"][key]
            lo, hi = end["program_bootstrap_95pct"][key]
            assert abs(wide - narrow - gap) < 1e-10 and lo <= gap <= hi
            data.append((seed, run["rows"], len(run["programs"]), key, narrow, wide, gap, lo, hi))
            ax.errorbar(gap, i + offset, xerr=[[gap - lo], [hi - gap]], fmt=marker,
                        color=color, markersize=4.2, linewidth=1.15, capsize=2,
                        label=label if i == 0 else None)

    ax.set(yticks=range(len(runs)), yticklabels=[f"{key}\n$n$ = {r['rows']:,}" for key, r in runs.items()],
           ylim=(len(runs) - 0.5, -0.5), xlim=(-2, 10.25),
           xlabel="Final-answer accuracy gap, wide minus narrow (percentage points)", ylabel="List split")
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_xticks(range(-2, 11, 2))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.025), ncol=3, frameon=False, borderaxespad=0,
              columnspacing=1.6, handletextpad=0.45)

    with OUTPUT.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "test_rows", "test_programs", "condition", "narrow_pct", "wide_pct",
                         "gap_pp", "lower_program_bootstrap_95pct", "upper_program_bootstrap_95pct"])
        writer.writerows(data)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(OUTPUT.with_suffix(f".{extension}"), dpi=600)


if __name__ == "__main__":
    main()
