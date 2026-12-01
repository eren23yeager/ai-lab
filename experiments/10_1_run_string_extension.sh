#!/bin/sh
set -eu

trial_python=/home/zihan/projects/gl_research/arxiv_innovation/.venv/bin/python
trial_root=runs/string_extension
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONFAULTHANDLER=1
export CUDA_VISIBLE_DEVICES=GPU-ed99edec-59db-f094-1d4e-cb4f654f0880

sha256sum -c "$trial_root/10_1_inputs.sha256"
for trial_width in 6 12; do
    trial_out="$trial_root/qwen_process_${trial_width}_1017_54617"
    test ! -e "$trial_out.json" && test ! -e "$trial_out.log"
    printf '%s starting split=1017 order=54617 width=%s GPU=%s\n' "$(date -Iseconds)" \
        "$trial_width" "$CUDA_VISIBLE_DEVICES"
    trial_status=0
    "$trial_python" -B experiments/4_1_train_string_lm.py --seed 1017 --coupled \
        --orbits "$trial_width" --order-seed 54617 --model .cache/qwen3_06b \
        --support diffuse --supervision process --epochs 8 --checkpoints 4 6 --terminal-mechanism \
        --output "$trial_out.json" > "$trial_out.log" 2>&1 || trial_status=$?
    printf '%s\n' "$trial_status" > "$trial_out.exit"
    test "$trial_status" -eq 0 || exit "$trial_status"
    printf '%s exited split=1017 order=54617 width=%s\n' "$(date -Iseconds)" "$trial_width"
done
sha256sum -c "$trial_root/10_1_inputs.sha256"
CUDA_VISIBLE_DEVICES='' "$trial_python" -B experiments/10_2_summarize_string_extension.py
