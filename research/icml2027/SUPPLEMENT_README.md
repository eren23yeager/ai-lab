# Reproducing Where Training Input Coverage Helps Compositional Execution

This supplement contains the exact task generators, training code, saved per-example evaluations, and scripts that recompute the paper's statistics. Each CPU rebuild uses the saved evaluations. The training commands independently regenerate them from the pinned starting checkpoints. Two stable labels identify the reference GPUs in the archived metadata.

## CPU rebuild

Extract the ZIP into an empty directory. From that directory, run the following on Linux x86-64 with Python 3.12.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  -r reproduction/requirements-cpu.txt
sh experiments/11_1_rebuild_results.sh .venv/bin/python
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -B experiments/13_3_rebuild_icml_replication.py
```

The first rebuild checks the archive manifest, regenerates fourteen historical JSON and CSV outputs and the allocation policy, and redraws the coverage-repair figure using `9_4_figure_1.csv`. The second regenerates the ordered training rows, test rows, and donor pairs for the new list replications, checks their budgets and evaluation records, and recomputes the fit-based extension selection and all eight paired primary contrasts. It verifies the results against `runs/icml_replication/12_3_results.json` and independently checks the post hoc Gemma 848 extension against `12_4_gemma_848_results.json`. The Qwen tokenizer is included under its upstream license for the historical CPU preflight. The CPU rebuild requires no checkpoint weights.

The second rebuild also verifies the post hoc second-state accuracies given the correct first state, counts of final answers helped or hurt by second-state repair, second-operation and held-out multiset breakdowns, and the Gemma 848/44448 fit audit. It recomputes `runs/icml_revision/14_1_revision_results.json` and checks the generated LaTeX table rows against `runs/icml_revision/revision_tables.tex`. The saved Gemma training check covers 108 programs crossed with the 12 permutations of one shared training multiset. A post hoc rerun reproduces the original evaluations and adds final-answer scores on all six shared training multisets in both arms and all six additional training multisets in the wide arm. The CPU rebuild regenerates the ordered fit-check rows, validates the rerun against the saved evaluations, and rebuilds the fit summary by multiset and terminal operation.

| Evidence | Saved outputs |
|---|---|
| Original list comparisons and coverage-repair figure | `runs/coverage_recheck/8_1_*.json`, `runs/terminal_mechanism/9_4_figure_1.csv` |
| Additional Qwen list training orders | `runs/coverage_orders/11_4_coverage_orders.json` |
| Exact terminal exposures and state substitutions | `runs/terminal_mechanism/9_1_*`, `runs/terminal_mechanism/9_3_terminal_intervention.json` |
| Independent string validation and equal-budget extension | `runs/string_validation/9_6_string_validation.json`, `runs/string_extension/10_2_string_extension.json` |
| Cross-checkpoint and new held-out-input replications | `runs/icml_replication/12_2_manifest.json`, `12_3_extension_selection.json`, `12_3_results.json`, and the named per-configuration directories |
| Post hoc Gemma 848 extension | `runs/icml_replication/12_4_gemma_848_results.json` and the eight-epoch arms in `runs/icml_replication/gemma_848_44448/` |
| Post hoc second-state, repair-count, and fit analyses | `runs/icml_revision/14_1_revision_results.json` and `runs/icml_revision/revision_tables.tex` |
| Full Gemma 848/44448 training-input fit | `runs/icml_revision/gemma_848_fit/14_5_training_fit_results.json` and per-row results in `runs/icml_revision/gemma_848_fit/attempt_1/` |
| Label allocation and order sensitivity | `runs/step_labels/7_2_summary.json`, `runs/step_labels/repeats/8_2_summary.json` |

## Regenerate model evaluations on CUDA

The reference runs use Linux x86-64, Python 3.12.3, an RTX 5090, PyTorch 2.12.0+cu130, and Transformers 5.10.2. Set up a CUDA environment with the corresponding wheel and use the remaining Python dependency pins in `reproduction/requirements-cpu.txt`. Download the checkpoints separately. Gemma access is managed by the model provider and requires accepting its terms. The hashes in `CHECKPOINTS.sha256` identify the exact weights and tokenizer used to train the models.

```sh
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --local-dir .cache/qwen3_06b
hf download google/gemma-3-1b-it --revision dcc83ea841ab6100d6b47a070329e1ba4cf78752 \
  --local-dir .cache/gemma_3_1b_it
sha256sum -c CHECKPOINTS.sha256
```

The list and string generators implement the operators in [DeepCoder](https://github.com/google-research/google-research/blob/215d34f3e54ac2151a866002fdbe6243a6a04631/latent_programmer/tasks/deepcoder/deepcoder_dsl.py) and the [public string DSL](https://github.com/PRIME-RL/RL-Compositionality/blob/dd9cd6608fa7dd9bd7ad59b9c98f6b07e24cafbd/examples/data_preprocess/string_data.py).

For example, run the first narrow Gemma arm as follows. Use a separate output directory and keep the same device and order seed within each pair.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0
mkdir -p runs/retrained
python -B experiments/4_1_train_string_lm.py --list-domain --seed 602 \
  --list-program-offset 0 --order-seed 44202 --orbits 6 --support diffuse \
  --supervision process --model .cache/gemma_3_1b_it --epochs 4 --terminal-mechanism \
  --output runs/retrained/gemma_602_44202_narrow.json
```

The list uses widths `6` and `12` (`--orbits`). These widths give 72 and 144 distinct compound inputs. Both arms use 17,280 example exposures, 290,304 supervised tokens, and 540 updates per epoch. `12_2_manifest.json` names the new configurations and contains their fingerprints. Phase A pairs Gemma on the existing 602 and 848 splits with the corresponding Qwen comparisons. Phase B uses both checkpoints on split 1143. The repair contrast is the wide-minus-narrow gap with generated states minus the gap with the correct second state supplied. Each phase requires at least three of four positive contrasts and positive means for both groups, grouping by split in A and checkpoint in B. In the frozen run order, the first two pairs with a seen-check arm below 95% are eligible for a paired eight-epoch extension. Run selected extensions with `--epochs 8 --checkpoints 4`. Four epochs remains the primary comparison.

The post hoc extension uses the same eight-epoch arguments with `--seed 848 --list-program-offset 3 --order-seed 44448` for both widths and the Gemma checkpoint. For this extension the narrow arm ran on reference device A and the wide arm ran on reference device B. The rebuild verifies the epoch-one and epoch-four evaluations and the epoch-four interventions against the primary runs. To regenerate the full training-input fit results, apply the supplied evaluation-only patch to a copy of the included trainer from the archive root:

```sh
mkdir -p runs/retrained
patch -o runs/retrained/4_1_train_string_lm.py experiments/4_1_train_string_lm.py \
  experiments/14_3_gemma_848_training_orbits.patch
```

Run this copy with `PYTHONPATH=experiments` and the same eight-epoch configuration on each width. Use a separate output path per arm.

Two attempts in one Gemma configuration failed before fine-tuning. The repaired trainer constructs state and mask arrays on the host with explicit integer and Boolean types before transferring them to the GPU. For each list configuration's model, split, and width, we compared the tensors for every dataset to the original construction on the CPU and obtained identical values, shapes, and types. The supplement uses this repaired constructor. The original successful runs were retained.

| Other run family | Arguments and seeds |
|---|---|
| Original lists | `--list-domain`, splits 601 and 602, offset 0, widths 6 and 12, `--supervision process` or `answer_loss`, four epochs |
| Rotated lists | `--list-domain --list-program-offset 3`, splits 825 and 848, widths 6 and 12, process, four epochs |
| List substitutions and additional orders | Same as list process runs for 602 and 848 with `--terminal-mechanism`. Additional orders 54202 and 64202 for 602, and 54448 and 64448 for 848 |
| Earlier string inputs | `--coupled`, splits 501 and 502, widths 6 and 12, process, one epoch |
| String validation | `--coupled --terminal-mechanism`, split 1008 with orders 44608 and 54608, split 1017 with orders 44617 and 54617, widths 6 and 12, process, four epochs |
| String extension | String validation on 1017 with order 54617, with `--epochs 8 --checkpoints 4 6` |

Use `--support diffuse --model .cache/qwen3_06b` for the earlier comparisons. The default shuffle seed is `43600 + split`. Fresh outputs use the actual device identifiers and can be compared by configuration, ordered-row hashes, budgets, and accuracy.

For the label allocation comparison, run `python -B experiments/7_1_allocate_step_labels.py train --seed 714 --arm guided --output runs/retrained/714_guided.json`. Repeat with splits 714 and 719 and the `guided`, `first`, `second`, and `random` arms. The alternative training shuffle is `--shuffle-seed` set to `53600 + split`, and the alternative quota-matched random assignment is `--random-seed` set to `58700 + split`. Refit `guided` under the alternative shuffle and cross both shuffles with both assignments for `random`.
