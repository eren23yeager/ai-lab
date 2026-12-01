"""Execute the frozen model and input holdout replications on two GPU lanes."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys


study = import_module("12_2_audit_icml_replication")
ROOT = study.ROOT


def sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def archive(paths):
    folder = paths[0].parent / datetime.now(timezone.utc).strftime("interrupted_%Y%m%dT%H%M%S_%fZ")
    folder.mkdir()
    for path in paths:
        if path.is_file():
            path.rename(folder / path.name)
            sync(folder / path.name)
    sync(folder)
    sync(folder.parent)
    print("preserved interrupted artifacts", folder, flush=True)


def train_width(name, spec, width, epochs):
    base = study.base_path(name, width, epochs)
    base.parent.mkdir(exist_ok=True)
    result, log, status = (base.with_suffix(suffix) for suffix in (".json", ".log", ".exit"))
    if any(path.exists() for path in (result, log, status)):
        try:
            study.audit(name, spec, width, epochs)
        except (AssertionError, OSError, ValueError, KeyError, IndexError):
            archive((result, log, status))
        else:
            print("reusing audited configuration", base, flush=True)
            return

    command = [sys.executable, "-B", "experiments/4_1_train_string_lm.py", "--list-domain", "--support", "diffuse",
               "--supervision", "process", "--terminal-mechanism", "--seed", str(spec["split"]),
               "--list-program-offset", str(spec["offset"]), "--order-seed", str(spec["order"]),
               "--orbits", str(width), "--epochs", str(epochs), "--model", study.MODELS[spec["model"]],
               "--output", str(result)]
    if epochs == 8:
        command.extend(["--checkpoints", "4"])
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": f"GPU-{study.GPUS[spec['gpu']]}", "HF_HUB_OFFLINE": "1",
           "TOKENIZERS_PARALLELISM": "false", "PYTHONFAULTHANDLER": "1"}
    for attempt in (1, 2):
        print(datetime.now().astimezone().isoformat(timespec="seconds"), "starting", base,
              env["CUDA_VISIBLE_DEVICES"], "attempt", attempt, flush=True)
        with log.open("x") as stream:
            code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env).returncode
        status.write_text(f"{code if code >= 0 else 128 - code}\n")
        for path in (result, log, status):
            if path.is_file():
                sync(path)
        sync(base.parent)
        if code == 0:
            study.audit(name, spec, width, epochs)
            print(datetime.now().astimezone().isoformat(timespec="seconds"), "audited", base, flush=True)
            return
        if attempt == 1 and code in (-11, 139) and not result.exists():
            archive((result, log, status))
        else:
            raise subprocess.CalledProcessError(code, command)


def run_lane(jobs, epochs):
    for name, spec in jobs:
        for width in study.WIDTHS:
            train_width(name, spec, width, epochs)


def run_batch(jobs, epochs):
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = [pool.submit(run_lane, [(k, v) for k, v in jobs if v["gpu"] == gpu], epochs)
                   for gpu in range(len(study.GPUS))]
        for job in pending:
            job.result()


def verify_inputs():
    subprocess.run(["sha256sum", "-c", str(ROOT / "12_1_inputs.sha256")], check=True)


def main():
    # The OS releases this lock if a reboot interrupts the controller.
    with (ROOT / "12_1_controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_inputs()
        manifest = json.loads(study.MANIFEST.read_text())
        for phase in ("A", "B"):
            run_batch([(name, spec) for name, spec in manifest.items() if spec["phase"] == phase], 4)
            print("audited all four-epoch configurations in phase", phase, flush=True)
        selection = study.select_extensions(manifest)
        path = ROOT / "12_3_extension_selection.json"
        path.write_text(json.dumps(selection, indent=2) + "\n")
        sync(path)
        sync(ROOT)
        print("selected eight-epoch pairs using seen fit only", selection["selected"], flush=True)
        run_batch([(name, manifest[name]) for name in selection["selected"]], 8)
        verify_inputs()
        print("ICML replication decisions", study.summarize_results(manifest, selection), flush=True)
        sync(ROOT / "12_3_results.json")
        sync(ROOT)


if __name__ == "__main__":
    main()
