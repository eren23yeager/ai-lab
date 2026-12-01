# Reproducing the coverage and state-repair experiments

The archive supports a CPU rebuild of the reported numbers and Figure 1 from the saved per-example evaluation records. A CUDA run can independently regenerate those records from the pinned public base model. The archive contains the inputs to the numerical analyses, the original derived values for comparison, the data generators, the Qwen tokenizer with its license, and the paper draft. Model weights are downloaded separately.

## CPU result rebuild

Use Linux x86-64 and Python 3.12 in a fresh extraction of `coverage_reproduction.tar.gz`.

```sh
tar -xzf coverage_reproduction.tar.gz
cd coverage_reproduction
python3.12 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  -r reproduction/requirements-cpu.txt
sh experiments/11_1_rebuild_results.sh .venv/bin/python
```

The rebuild first checks `SHA256SUMS`, regenerates the held-out inputs and programs, recomputes the saved summaries and Figure 1, and verifies 14 regenerated JSON and CSV files against `REBUILT.sha256`. It also rederives the allocation policy and compares it byte for byte. The final figure exports are `runs/terminal_mechanism/9_4_figure_1.{pdf,svg,png,csv}`. The CSV is checked byte for byte. Vector and raster encodings depend on font libraries and PDF metadata. No CUDA device or model download is needed for this workflow. Run the rebuild in a fresh extraction to verify the original archive again.

| Result | Inputs and regenerated outputs |
|---|---|
| List coverage and Figure 1 | `runs/list_domain/`, `runs/coverage_recheck/`, `runs/terminal_mechanism/9_4_figure_1.*` |
| List training-order replication | `runs/coverage_orders/11_4_coverage_orders.json` |
| Exact terminal exposure and substitutions | `runs/terminal_mechanism/9_1_*`, `runs/terminal_mechanism/9_3_*` |
| String validation and extension | `runs/string_validation/9_6_string_validation.json`, `runs/string_extension/10_2_string_extension.json` |
| Label allocation and order sensitivity | `runs/step_labels/7_2_summary.json`, `runs/step_labels/repeats/8_2_summary.json` |

## Regenerate model outputs on CUDA

The reference trainings used Linux x86-64, Python 3.12.3, an RTX 5090, PyTorch 2.12.0+cu130, Transformers 5.10.2, NumPy 2.4.6, Tokenizers 0.22.2 and Safetensors 0.8.0. Install the CUDA wheel in a separate environment. The CPU lock gives the remaining Python package versions used in the independent analysis environment. Download the Qwen3-0.6B Base checkpoint at `c1899de289a04d12100db370d81485cdf75e47ca` using the Hugging Face CLI.

```sh
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --local-dir .cache/qwen3_06b
sha256sum -c <<'EOF'
f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b  .cache/qwen3_06b/model.safetensors
aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4  .cache/qwen3_06b/tokenizer.json
EOF
```

The generators use public list and string operators. Their upstream revisions are `215d34f3e54ac2151a866002fdbe6243a6a04631` (DeepCoder) and `dd9cd6608fa7dd9bd7ad59b9c98f6b07e24cafbd` (string operators). The Python generators implement the operations directly. [DeepCoder source](https://github.com/google-research/google-research/blob/215d34f3e54ac2151a866002fdbe6243a6a04631/latent_programmer/tasks/deepcoder/deepcoder_dsl.py) · [String source](https://github.com/PRIME-RL/RL-Compositionality/blob/dd9cd6608fa7dd9bd7ad59b9c98f6b07e24cafbd/examples/data_preprocess/string_data.py)

Run matching widths on the same device for each split and training order. Use a new output directory to preserve the archived evidence. A representative list run with a terminal substitution evaluation is

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0
mkdir -p runs/retrained
python -B experiments/4_1_train_string_lm.py --seed 848 --list-domain \
  --list-program-offset 3 --orbits 6 --support diffuse --supervision process \
  --model .cache/qwen3_06b --epochs 4 --terminal-mechanism \
  --output runs/retrained/list_848_narrow.json
```

| Run family | Parameters added to the common trainer |
|---|---|
| Original list coverage | `--list-domain`, splits 601 and 602, offset 0, widths 6 and 12, `process` and `answer_loss`, four epochs |
| Rotated list coverage | `--list-domain --list-program-offset 3`, splits 825 and 848, widths 6 and 12, `process`, four epochs |
| List substitutions | Repeat the `process` arms on 602 and 848 with `--terminal-mechanism` |
| List training-order replication | Same as list substitutions, with orders 54202 and 64202 for 602 and orders 54448 and 64448 for 848 |
| Earlier string controls | `--coupled`, splits 501 and 502, widths 6 and 12, `process`, one epoch |
| String validation | `--coupled --terminal-mechanism`, split 1008 with orders 44608 and 54608, split 1017 with orders 44617 and 54617, widths 6 and 12, `process`, four epochs |
| String extension | Same as string validation for split 1017 and order 54617, with `--epochs 8 --checkpoints 4 6` |

Use `--support diffuse` throughout and `--order-seed` for an explicit order from the table. Without that flag the trainer uses `43600 + split`. The historical list and string substitutions used the same within-pair assignment of data and evaluation rows as the standard evaluations. The archive's analysis scripts audit the recorded historical GPU identifiers. Fresh CUDA runs can be compared by configuration, row hashes, budgets, and measured accuracy.

For label allocation, run `python -B experiments/7_1_allocate_step_labels.py train --seed 714 --arm guided --output runs/retrained/714_guided.json` from the root. Repeat on splits 714 and 719 for `guided`, `first`, `second` and `random`. The original training order is `43600 + split`, and the alternative is `53600 + split`, passed as `--shuffle-seed`. The original random assignment uses the allocation RNG and the alternative uses `--random-seed` set to `58700 + split`. Repeat `guided` with the alternative training order and cross both training orders with both assignments for `random`. The supplied `7_1_policy.json` fixes the development quotas and records the input fingerprints. [Allocation runs and seed definitions](STEP_LABEL_RESULTS.md)
