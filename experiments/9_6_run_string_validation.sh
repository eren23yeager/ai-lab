#!/bin/sh
set -eu

trial_python=/home/zihan/projects/gl_research/arxiv_innovation/.venv/bin/python
trial_root=runs/string_validation
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

run_split() (
    trial_seed=$1
    export CUDA_VISIBLE_DEVICES=$2
    for trial_order in "$((43600 + trial_seed))" "$((53600 + trial_seed))"; do
        for trial_width in 6 12; do
            trial_out="$trial_root/qwen_process_${trial_width}_${trial_seed}_${trial_order}"
            test ! -e "$trial_out.json" && test ! -e "$trial_out.log" || exit 1
            printf '%s starting split=%s order=%s width=%s GPU=%s\n' "$(date -Iseconds)" \
                "$trial_seed" "$trial_order" "$trial_width" "$CUDA_VISIBLE_DEVICES"
            trial_status=0
            "$trial_python" -B experiments/4_1_train_string_lm.py --seed "$trial_seed" --coupled \
                --orbits "$trial_width" --order-seed "$trial_order" --model .cache/qwen3_06b \
                --support diffuse --supervision process --epochs 4 --terminal-mechanism \
                --output "$trial_out.json" > "$trial_out.log" 2>&1 || trial_status=$?
            printf '%s\n' "$trial_status" > "$trial_out.exit"
            test "$trial_status" -eq 0 || exit "$trial_status"
            printf '%s exited split=%s order=%s width=%s\n' "$(date -Iseconds)" \
                "$trial_seed" "$trial_order" "$trial_width"
        done
    done
)

test -s runs/terminal_mechanism/9_3_terminal_intervention.json
test -s "$trial_root/9_6_locked_design.md"
sha256sum -c "$trial_root/9_6_inputs.sha256"
run_split 1008 GPU-11e3e573-d028-41f7-5f02-5d655db5971a &
trial_pid_1008=$!
run_split 1017 GPU-ed99edec-59db-f094-1d4e-cb4f654f0880 &
trial_pid_1017=$!
trial_status=0
wait "$trial_pid_1008" || trial_status=$?
wait "$trial_pid_1017" || trial_status=$?
test "$trial_status" -eq 0 || exit "$trial_status"
sha256sum -c "$trial_root/9_6_inputs.sha256"
CUDA_VISIBLE_DEVICES='' "$trial_python" -B experiments/9_6_summarize_string_validation.py
