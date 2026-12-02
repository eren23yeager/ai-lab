#!/bin/sh
# Build the archive and verify its scientific checks from a clean extraction.
set -eu

trial_python=${1:?Pass the absolute path to the pinned CPU Python.}
trial_root="$PWD/runs/icml_submission"
trial_archive="$trial_root/icml_2027_supplement.zip"
trial_figure="$PWD/runs/terminal_mechanism/9_4_figure_1.png"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

"$trial_python" -B experiments/13_2_pack_icml_supplement.py
trial_verify=$(mktemp -d "$trial_root/supplement_verify.XXXXXX")
printf 'Clean extraction: %s\n' "$trial_verify"
unzip -tq "$trial_archive"
unzip -q "$trial_archive" -d "$trial_verify"
(
    cd "$trial_verify"
    sh experiments/11_1_rebuild_results.sh "$trial_python"
    "$trial_python" -B experiments/13_3_rebuild_icml_replication.py
    cmp "$trial_figure" runs/terminal_mechanism/9_4_figure_1.png
)
sha256sum runs/icml_submission/icml_2027_supplement.zip > "$trial_root/icml_2027_supplement.sha256"
sha256sum -c "$trial_root/icml_2027_supplement.sha256"
