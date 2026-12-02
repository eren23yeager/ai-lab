"""Draw the matched training extensions from the three audited CPU summaries."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs/icml_submission/convergence_extensions"
GAP = "wide_minus_narrow_pp"
BLUE = "#1f77b4"
ORANGE = "#b9500b"


def main():
    replication = json.loads((ROOT / "runs/icml_replication/12_3_results.json").read_text())
    gemma_848 = json.loads((ROOT / "runs/icml_replication/12_4_gemma_848_results.json").read_text())
    strings = json.loads((ROOT / "runs/string_extension/10_2_string_extension.json").read_text())
    list_epochs = ("4", "8")
    string_epochs = ("4", "6", "8")
    gemma_1143 = [
        replication[stage]["gemma_1143_44743"] for stage in ("primary", "extended")
    ]
    string_runs = [strings["checkpoints"][epoch] for epoch in string_epochs]

    panels = (
        (
            "(a) Gemma list 1143 / 44743",
            list_epochs,
            [run["checkpoints"][epoch]["all"][GAP]["both"]
             for epoch, run in zip(list_epochs, gemma_1143, strict=True)],
            [run["terminal_intervention"]["all"]["replace_second_follow"][GAP]
             for run in gemma_1143],
            [run["fit_pct"][epoch]
             for epoch, run in zip(list_epochs, gemma_1143, strict=True)],
        ),
        (
            "(b) Gemma list 848 / 44448",
            list_epochs,
            [gemma_848["all_rows"][epoch][GAP]["both"] for epoch in list_epochs],
            [gemma_848["following"][epoch][GAP] for epoch in list_epochs],
            [gemma_848["fit_pct"][epoch] for epoch in list_epochs],
        ),
        (
            "(c) Qwen string 1017 / 54617",
            string_epochs,
            [run["heldout_final_pct"]["12"]["both"] - run["heldout_final_pct"]["6"]["both"]
             for run in string_runs],
            [run["terminal_intervention"]["all"]["replace_second_follow"][GAP]
             for run in string_runs],
            [{width: metrics["all"]["pct"] for width, metrics in run["seen_training_input_fit"].items()}
             for run in string_runs],
        ),
    )

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.25, top=0.77, wspace=0.17)
    for ax, (title, epochs, both, following, fit) in zip(axes, panels, strict=True):
        x = list(map(int, epochs))
        ax.axhline(0, color="#777777", linewidth=0.8, linestyle="--", zorder=1)
        ax.grid(axis="y", color="#e4e7eb", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.plot(x, both, "-o", color=BLUE, linewidth=1.4, markersize=4.2,
                label="Both-states residual")
        ax.plot(x, following, "-s", color=ORANGE, linewidth=1.4, markersize=4,
                label="Substitution following")
        for epoch, gold_gap, following_gap in zip(x, both, following, strict=True):
            direction = 1 if gold_gap >= following_gap else -1
            for gap, offset, color in ((gold_gap, direction, BLUE),
                                       (following_gap, -direction, ORANGE)):
                ax.annotate(f"{gap:+.2f}", (epoch, gap), xytext=(0, 4 * offset),
                            textcoords="offset points", ha="center",
                            va="bottom" if offset > 0 else "top", fontsize=7.2, color=color,
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.35})
        ax.set(xlim=(3.2, 8.8), ylim=(-13, 31), xticks=x,
               yticks=(-10, 0, 10, 20, 30))
        ax.set_title(title, fontsize=8.8, fontweight="bold", y=1.30, pad=0)
        narrow_start, narrow_end = (fit[i]["6"] for i in (0, -1))
        wide_start, wide_end = (fit[i]["12"] for i in (0, -1))
        ax.text(0.5, 1.055, f"Seen fit (%)  N {narrow_start:.1f} → {narrow_end:.1f}\n"
                f"W {wide_start:.1f} → {wide_end:.1f}",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=7.2)

    axes[0].set_ylabel("Wide minus narrow (pp)")
    fig.supxlabel("Training epoch", x=0.54, y=0.11, fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.54, 0.02))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"Saved {OUTPUT.with_suffix('.pdf')} and {OUTPUT.with_suffix('.png')}")


if __name__ == "__main__":
    main()
