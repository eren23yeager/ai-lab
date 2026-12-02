"""Package the audited experiments as an anonymous ICML supplementary ZIP."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tarfile
from zipfile import ZIP_DEFLATED, ZipFile


HISTORICAL = Path("runs/submission/coverage_reproduction.tar.gz")
REPLICATION = Path("runs/icml_replication")
OUTPUT = Path("runs/icml_submission/icml_2027_supplement.zip")
ALIASES = {
    b"11e3e573-d028-41f7-5f02-5d655db5971a": b"reference-device-a",
    b"ed99edec-59db-f094-1d4e-cb4f654f0880": b"reference-device-b",
    b"/mnt/data/models/gemma-3-1b-it": b".cache/gemma_3_1b_it",
}


def anonymous(data):
    for original, alias in ALIASES.items():
        data = data.replace(original, alias)
    return data


def hashes(files, names):
    return "".join(f"{sha256(files[name]).hexdigest()}  {name}\n" for name in names).encode()


def historical_files():
    subprocess.run(["sha256sum", "-c", str(HISTORICAL.with_name("coverage_reproduction.sha256"))], check=True)
    files = {}
    with tarfile.open(HISTORICAL) as archive:
        for member in archive.getmembers():
            path = Path(member.name).relative_to("coverage_reproduction")
            if not member.isfile() or path.parts[0] not in ("experiments", "reproduction", "runs", ".cache"):
                continue
            if path.suffix in (".md", ".pdf", ".png", ".svg"):
                continue
            data = archive.extractfile(member).read()
            files[path.as_posix()] = anonymous(data) if path.suffix in (".py", ".json", ".log") else data
        rebuilt = archive.extractfile("coverage_reproduction/REBUILT.sha256").read().decode()

    # These are hashes of the recorded files, separate from the immutable ordered-row hashes.
    audit = "runs/terminal_mechanism/9_1_terminal_audit.json"
    report = json.loads(files[audit])
    for split, folder in ((602, "list_domain"), (848, "coverage_recheck")):
        for width in (6, 12):
            path = f"runs/{folder}/qwen_process_{width}_{split}.json"
            report[str(split)]["historical_json_sha256"][str(width)] = sha256(files[path]).hexdigest()
    files[audit] = (json.dumps(report, indent=2) + "\n").encode()
    files["REBUILT.sha256"] = hashes(files, [line.split()[1] for line in rebuilt.splitlines()])
    return files


def replication_files():
    exits = (REPLICATION / "12_1_controller.exit", *REPLICATION.glob("12_1_recovery*.exit"))
    assert any(path.is_file() and path.read_text().strip() == "0" for path in exits)
    locked = REPLICATION / "12_1_inputs.sha256"
    subprocess.run(["sha256sum", "-c", str(locked)], check=True)
    checkpoints = [anonymous(line) for line in locked.read_bytes().splitlines(keepends=True)
                   if b"/mnt/data/models/gemma-3-1b-it/" in line or b".cache/qwen3_06b/" in line]
    files = {"CHECKPOINTS.sha256": b"".join(checkpoints)}
    manifest = REPLICATION / "12_2_manifest.json"
    selection = REPLICATION / "12_3_extension_selection.json"
    expected = REPLICATION / "12_3_results.json"
    assert (REPLICATION / "12_4_gemma_848_controller.exit").read_text().strip() == "0"
    paths = [manifest, selection, expected, Path("experiments/4_1_train_string_lm.py"),
             REPLICATION / "12_4_gemma_848_results.json",
             Path("experiments/12_2_audit_icml_replication.py"),
             Path("experiments/12_4_summarize_gemma_848.py"),
             Path("experiments/13_3_rebuild_icml_replication.py"),
             Path("experiments/14_1_analyze_icml_revision.py"),
             Path("experiments/14_2_render_icml_revision_tables.py"),
             Path("runs/icml_revision/14_1_revision_results.json"),
             Path("runs/icml_revision/revision_tables.tex"),
             Path("experiments/14_3_gemma_848_training_orbits.patch"),
             Path("experiments/14_5_summarize_gemma_848_training_fit.py"),
             Path("runs/icml_revision/gemma_848_fit/14_5_training_fit_results.json")]
    training_fit = Path("runs/icml_revision/gemma_848_fit/attempt_1")
    for width in (6, 12):
        paths.extend(training_fit / f"width_{width}.{suffix}" for suffix in ("json", "log", "exit"))
    jobs = [(name, 4) for name in json.loads(manifest.read_text())]
    jobs.extend((name, 8) for name in json.loads(selection.read_text())["selected"])
    jobs.append(("gemma_848_44448", 8))
    for name, epochs in jobs:
        for width in (6, 12):
            base = REPLICATION / name / f"width_{width}_epochs_{epochs}"
            paths.extend(base.with_suffix(suffix) for suffix in (".json", ".log", ".exit"))
    files.update({path.as_posix(): anonymous(path.read_bytes()) for path in paths})
    return files


def main():
    files = historical_files()
    files.update(replication_files())
    files["README.md"] = Path("research/icml2027/SUPPLEMENT_README.md").read_bytes()
    files["SHA256SUMS"] = hashes(files, sorted(files))
    for name, data in files.items():
        for marker in (*ALIASES, b"/home/zihan", b"Quant-Beta", b"ai_lab_terminal"):
            assert marker not in data and marker not in name.encode(), name
    with ZipFile(OUTPUT, "x", ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            archive.writestr(name, data)
    print(OUTPUT, OUTPUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
