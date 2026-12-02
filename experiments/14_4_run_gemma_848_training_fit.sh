#!/bin/sh
# Re-run the two recorded Gemma 848 arms with extra training-only evaluations.
set -eu
trial_python=${1:?Pass the pinned CUDA Python.}
trial_root=${2:?Pass a new output directory.}
mkdir "$trial_root"
sha256sum -c runs/icml_replication/12_1_inputs.sha256
sha256sum -c runs/icml_replication/12_4_gemma_848_primary.sha256
patch --silent -o "$trial_root/4_1_train_string_lm.py" experiments/4_1_train_string_lm.py \
  experiments/14_3_gemma_848_training_orbits.patch
sha256sum experiments/4_1_train_string_lm.py experiments/14_3_gemma_848_training_orbits.patch \
  "$trial_root/4_1_train_string_lm.py" \
  runs/icml_replication/gemma_848_44448/width_*_epochs_8.json > "$trial_root/inputs.sha256"
export PYTHONPATH="$PWD/experiments" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONFAULTHANDLER=1

run_width() {
    trial_width=$1
    trial_gpu=$2
    trial_arm_status=0
    CUDA_VISIBLE_DEVICES="$trial_gpu" "$trial_python" -B "$trial_root/4_1_train_string_lm.py" \
      --list-domain --list-program-offset 3 --seed 848 --order-seed 44448 \
      --orbits "$trial_width" --support diffuse --supervision process \
      --model /mnt/data/models/gemma-3-1b-it --epochs 8 --checkpoints 4 --terminal-mechanism \
      --output "$trial_root/width_$trial_width.json" > "$trial_root/width_$trial_width.log" 2>&1 \
      || trial_arm_status=$?
    printf '%s\n' "$trial_arm_status" > "$trial_root/width_$trial_width.exit"
    return "$trial_arm_status"
}

run_width 6 GPU-11e3e573-d028-41f7-5f02-5d655db5971a &
trial_narrow=$!
run_width 12 GPU-ed99edec-59db-f094-1d4e-cb4f654f0880 &
trial_wide=$!
trial_status=0
wait "$trial_narrow" || trial_status=$?
wait "$trial_wide" || trial_status=$?
exit "$trial_status"
