#!/bin/sh
# Run from the extracted bundle root.
set -eu

trial_python=${1:-python3}
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

sha256sum -c SHA256SUMS
trial_tmp=$(mktemp -d)
trap 'rm -r "$trial_tmp"' EXIT
"$trial_python" -B experiments/6_2_summarize_list_domain.py
"$trial_python" -B experiments/7_1_allocate_step_labels.py freeze --policy "$trial_tmp/allocation.json"
cmp "$trial_tmp/allocation.json" runs/step_labels/7_1_policy.json
"$trial_python" -B experiments/7_2_summarize_step_labels.py
"$trial_python" -B experiments/8_2_summarize_allocation_repeats.py
"$trial_python" -B experiments/8_1_analyze_coverage_replication.py --historical
"$trial_python" -B experiments/8_1_analyze_coverage_replication.py
"$trial_python" -B experiments/9_1_audit_terminal_transitions.py
"$trial_python" -B experiments/9_3_summarize_terminal_intervention.py
"$trial_python" -B experiments/9_4_plot_coverage_repairs.py
"$trial_python" -B experiments/9_5_preflight_string_splits.py
"$trial_python" -B experiments/9_6_summarize_string_validation.py
"$trial_python" -B experiments/10_2_summarize_string_extension.py
"$trial_python" -B experiments/11_4_summarize_coverage_orders.py
sha256sum -c REBUILT.sha256
