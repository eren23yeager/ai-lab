"""Pack the paper's executable generators and immutable result inputs."""
import hashlib
import io
import tarfile
from pathlib import Path


PREFIX = Path("coverage_reproduction")
OUT = Path("runs/submission/coverage_reproduction.tar.gz")
FILES = (
    "experiments/4_1_train_string_lm.py", "experiments/stage_4_1_string_programs.py",
    "experiments/stage_5_1_coupled_strings.py", "experiments/stage_6_1_list_programs.py",
    "experiments/stage_9_2_terminal_intervention.py", "experiments/6_2_summarize_list_domain.py",
    "experiments/7_1_allocate_step_labels.py", "experiments/7_2_summarize_step_labels.py",
    "experiments/8_1_analyze_coverage_replication.py", "experiments/8_2_summarize_allocation_repeats.py",
    "experiments/9_1_audit_terminal_transitions.py", "experiments/9_3_summarize_terminal_intervention.py",
    "experiments/9_4_plot_coverage_repairs.py", "experiments/9_5_preflight_string_splits.py",
    "experiments/9_6_summarize_string_validation.py", "experiments/10_2_summarize_string_extension.py",
    "experiments/11_1_rebuild_results.sh", "experiments/11_4_summarize_coverage_orders.py",
    "reproduction/requirements-cpu.txt",
    "research/STEP_LABEL_PAPER_DRAFT.md", "research/REPRODUCIBILITY.md", "research/PILOT_DESIGNS.md",
    "research/LIST_DOMAIN_DESIGN.md", "research/LIST_DOMAIN_RESULTS.md", "research/STEP_LABEL_RESULTS.md",
    "research/COVERAGE_RECHECK_RESULTS.md", "research/TERMINAL_MECHANISM_RESULTS.md",
    "research/EXPERIMENTS.md", "research/LITERATURE.md", "research/COUPLED_INPUT_RESULTS.md",
    "research/COUPLED_INPUT_DESIGN.md", "research/OPEN_MODEL_RESULTS.md",
    ".cache/qwen3_06b/LICENSE", ".cache/qwen3_06b/config.json",
    ".cache/qwen3_06b/tokenizer.json", ".cache/qwen3_06b/tokenizer_config.json",
    "runs/string_validation/9_6_locked_design.md", "runs/string_extension/10_1_locked_design.md",
    "runs/coverage_orders/11_3_locked_design.md",
)
REBUILT = (
    "runs/list_domain/6_2_list_domain_summary.json", "runs/step_labels/7_2_summary.json",
    "runs/step_labels/repeats/8_2_summary.json", "runs/coverage_recheck/8_1_existing_reanalysis.json",
    "runs/coverage_recheck/8_1_new_coverage.json", "runs/terminal_mechanism/9_1_terminal_audit.json",
    "runs/terminal_mechanism/9_1_terminal_rows_602.csv", "runs/terminal_mechanism/9_1_terminal_rows_848.csv",
    "runs/terminal_mechanism/9_3_terminal_intervention.json", "runs/terminal_mechanism/9_4_figure_1.csv",
    "runs/terminal_mechanism/9_5_string_preflight.json", "runs/string_validation/9_6_string_validation.json",
    "runs/string_extension/10_2_string_extension.json", "runs/coverage_orders/11_4_coverage_orders.json",
)


def hashes(paths):
    return "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in paths).encode()


def main():
    paths = set(map(Path, (*FILES, *REBUILT)))
    for directory in ("list_domain", "coverage_recheck", "terminal_mechanism", "string_validation", "string_extension",
                      "coverage_orders/54202", "coverage_orders/64202", "coverage_orders/54448", "coverage_orders/64448"):
        for suffix in ("json", "log", "exit"):
            paths.update(Path("runs", directory).glob(f"qwen_*.{suffix}"))
    paths.update(Path("runs/coupled").glob("qwen_process_*.json"))
    for directory in ("step_labels", "step_labels/repeats"):
        for path in Path("runs", directory).glob("[0-9]*.json"):
            if "failure" not in path.name:
                paths.add(path)
    paths.update(Path("runs/terminal_mechanism").glob("9_4_figure_1.*"))
    assert all(p.is_file() and not p.is_symlink() for p in paths)
    OUT.parent.mkdir(exist_ok=True)
    with tarfile.open(OUT, "w:gz") as archive:
        for path in sorted(paths):
            archive.add(path, arcname=str(PREFIX / path), recursive=False)
        for name, payload in (("SHA256SUMS", hashes(sorted(paths))), ("REBUILT.sha256", hashes(map(Path, REBUILT)))):
            entry = tarfile.TarInfo(str(PREFIX / name))
            entry.size = len(payload)
            archive.addfile(entry, io.BytesIO(payload))
    print(OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
