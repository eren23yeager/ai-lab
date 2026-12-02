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

## ICML submission staging

The historical baseline of the anonymous supplement is staged in `runs/icml_submission/reproduction.JA6XSE/icml_reproduction/`. The copy uses two stable reference-device labels in place of workstation hardware identifiers and a relative default checkpoint path. Row-level predictions, ordered-data hashes, seeds and budgets are preserved. Historical JSON file hashes in the terminal audit were recomputed for the staged copies. The baseline passed the CPU rebuild of all fourteen JSON and CSV outputs, including exact regeneration of the allocation policy. The log is `runs/icml_submission/reproduction.JA6XSE/13_2_anonymous_cpu.log`. The original archive and run files remain available for comparison.

`experiments/13_2_pack_icml_supplement.py` verifies the historical archive hash and the frozen ICML input hashes, projects the allowlisted evaluation files into an anonymous ZIP, and includes the CPU rebuild and checkpoint instructions from `icml2027/SUPPLEMENT_README.md`. The historical projection matches all 141 files of the independently rebuilt staging copy, including its rebuild manifest. `experiments/13_3_rebuild_icml_replication.py` independently matched the frozen data, token and update counts, and donor-pair fingerprints for all eight pairs. The checkpoint instructions pin Gemma at `dcc83ea841ab6100d6b47a070329e1ba4cf78752`; its Hub file identifiers match the local frozen weights and tokenizer.

The clean preflight used the repaired trainer and anonymous inputs in `runs/icml_submission/supplement_preflight.IsYdEq/`. It passed all fourteen historical output checks, reproduced the label-allocation policy, and independently matched the new frozen data and intervention plans. The historical rebuild log is `13_2_historical_cpu.log` in that directory.

The December 1 anonymous archive contained 203 files. Its clean extraction at `runs/icml_submission/supplement_verify.HVhj8c/` rebuilt fourteen historical outputs, the allocation policy, all eight primary replication pairs and the selected extension, and Figure 1. The rebuilt summary and Figure 1 PNG matched the archived data and manuscript figure byte for byte. [December 1 verification log](../runs/icml_submission/13_4_verification.log)

The updated anonymous archive at `runs/icml_submission/icml_2027_supplement.zip` contains 211 files, including the per-row Gemma 848 eight-epoch evaluations and the post hoc summary. Two clean CPU extractions rebuilt the historical and primary replication results and matched the new summary byte for byte. The archive passes the ZIP integrity and SHA-256 checks. The first verification attempt stopped at a training-row fingerprint assertion for the historical string validation. The archived inputs matched the previous successful extraction byte for byte, and the same assertion passed in an isolated rerun and in both complete clean rebuilds. See the packaged README for the CPU and CUDA commands. [Verification log](../runs/icml_submission/13_4_gemma_848_verification_retry.log) · [Independent clean rebuild](../runs/icml_submission/13_4_gemma_848_clean_repeat.log)

Generate Figure 3 from the audited `12_3_results.json`, `12_4_gemma_848_results.json`, and `10_2_string_extension.json` summaries before building the anonymous manuscript. The plotting script uses Matplotlib (verified with 3.10.9) and writes a vector PDF and a 300 DPI PNG to `runs/icml_submission/`. Run from the repository root with the existing CPU environment.

```sh
runs/icml_submission/.venv_cpu/bin/python -B experiments/13_5_plot_convergence_extensions.py
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  runs/icml_submission/.venv_cpu/bin/python -B experiments/14_1_analyze_icml_revision.py
# The full training-fit summary uses the saved GPU evaluations.
runs/icml_submission/.venv_cpu/bin/python -B experiments/14_5_summarize_gemma_848_training_fit.py
runs/icml_submission/.venv_cpu/bin/python -B experiments/14_2_render_icml_revision_tables.py
sh experiments/13_1_build_icml_pdf.sh
```

The build verifies the official template archive in `.cache/icml2027/icml2027.zip` and uses the local TeX package search path `.cache/icml2027/texmf/tex/latex/`. On a minimal TeX Live installation, the needed `eso-pic`, `forloop`, and `caption` package trees can be extracted from the corresponding TeX Live archive packages. The draft, per-build log, and rendered page previews are in `runs/icml_submission/`.

The December 2 revision adds the post hoc diagnostic JSON and generated LaTeX table rows to the anonymous supplement. The clean CPU rebuild independently regenerates both byte for byte. The PDF uses those same rows, and its primary table and five affected appendix tables match the rebuilt data. The revision archive contains 215 files. [CPU rebuild log](../runs/icml_submission/13_4_revision_verification.log) · [PDF table audit](../runs/icml_revision/14_3_pdf_audit.log)

The expanded Gemma 848/44448 archive contains 224 files. The clean CPU rebuild checks the original per-example evaluations against the new reruns, reconstructs every training multiset and its ordered fingerprint, and reproduces the full training-fit summary and the LaTeX table byte for byte. The evaluation-only patch applies to the anonymous trainer included in the archive. The final PDF uses the verified table rows. [CPU rebuild](../runs/icml_submission/13_4_training_fit_verification.log) · [PDF audit](../runs/icml_revision/gemma_848_fit/14_6_pdf_audit.log)
