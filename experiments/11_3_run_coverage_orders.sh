#!/bin/sh
set -eu

trial_python=$1
trial_root=runs/coverage_orders
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONFAULTHANDLER=1

train_width() {
    trial_status=0
    "$trial_python" -B experiments/4_1_train_string_lm.py --seed "$trial_split" \
        --list-domain --list-program-offset "$trial_offset" --orbits "$trial_width" \
        --order-seed "$trial_order" --support diffuse --supervision process --epochs 4 \
        --model .cache/qwen3_06b --terminal-mechanism --output "$trial_out.json" \
        > "$trial_out.log" 2>&1 || trial_status=$?
    printf '%s\n' "$trial_status" > "$trial_out.exit"
    return "$trial_status"
}

run_split() (
    trial_split=$1
    trial_offset=$2
    export CUDA_VISIBLE_DEVICES=$3
    for trial_order in "$((53600 + trial_split))" "$((63600 + trial_split))"; do
        mkdir -p "$trial_root/$trial_order"
        for trial_width in 6 12; do
            trial_out="$trial_root/$trial_order/qwen_process_${trial_width}_${trial_split}"
            if test -e "$trial_out.json" || test -e "$trial_out.log"; then
                exit 1
            fi
            printf '%s starting split=%s order=%s width=%s GPU=%s\n' "$(date -Iseconds)" \
                "$trial_split" "$trial_order" "$trial_width" "$CUDA_VISIBLE_DEVICES"
            if train_width; then
                :
            elif test "$trial_status" -eq 139 && test ! -e "$trial_out.json"; then
                mv "$trial_out.log" "$trial_out.no_output_failure.log"
                mv "$trial_out.exit" "$trial_out.no_output_failure.exit"
                printf '%s retrying %s after exit 139 without JSON\n' "$(date -Iseconds)" "$trial_out"
                train_width
            else
                exit "$trial_status"
            fi
            printf '%s exited split=%s order=%s width=%s\n' "$(date -Iseconds)" \
                "$trial_split" "$trial_order" "$trial_width"
        done
    done
)

sha256sum -c "$trial_root/11_3_inputs.sha256"
run_split 602 0 GPU-11e3e573-d028-41f7-5f02-5d655db5971a &
trial_pid_602=$!
run_split 848 3 GPU-ed99edec-59db-f094-1d4e-cb4f654f0880 &
trial_pid_848=$!
trial_status=0
wait "$trial_pid_602" || trial_status=$?
wait "$trial_pid_848" || trial_status=$?
test "$trial_status" -eq 0 || exit "$trial_status"
sha256sum -c "$trial_root/11_3_inputs.sha256"
CUDA_VISIBLE_DEVICES='' "$trial_python" -B experiments/11_4_summarize_coverage_orders.py
