"""Select new coupled-string holdouts and audit their paired data budgets on CPU."""
import json
from collections import Counter
from importlib import import_module
from pathlib import Path

from transformers import AutoTokenizer

from stage_4_1_string_programs import source_inputs
from stage_5_1_coupled_strings import coupled_inputs, make_coupled_data
from stage_9_2_terminal_intervention import CONDITIONS, SPLIT, fingerprint, pair_plan


def main():
    trainer = import_module("4_1_train_string_lm")
    tok = AutoTokenizer.from_pretrained(".cache/qwen3_06b", local_files_only=True)
    previous = [coupled_inputs(seed) for seed in (501, 502)]
    old_holdout = {value for groups in previous for value in groups[-1]}
    old_training = {value for groups in previous for group in groups[:2] for value in group}
    gemma_holdout = {value for seed, orbits in ((401, 4), (402, 4), (403, 12), (404, 12))
                     for value in source_inputs(seed, orbits)[-1]}
    used = set(old_holdout)
    result = {}
    rejected = {}
    for seed in range(1001, 3001):
        heldout = set(coupled_inputs(seed)[-1])
        if used & heldout:
            continue
        narrow, tests, _ = make_coupled_data(seed, 6)
        atomic_overlap = heldout & {row[0] for row in tests["atoms_train"]}
        if atomic_overlap:
            rejected[seed] = len(atomic_overlap)
            continue
        used.update(heldout)
        wide, wide_tests, _ = make_coupled_data(seed, 12)
        assert tests == wide_tests
        trainings = {6: narrow["diffuse"], 12: wide["diffuse"]}
        assert len(trainings[6]) == len(trainings[12]) == 14688
        assert Counter(r[1] for r in trainings[6]) == Counter(r[1] for r in trainings[12])
        assert trainings[6][-1728:] == trainings[12][-1728:]
        budgets = {}
        for width, rows in trainings.items():
            prompts, _, _, _, valid = trainer.format_rows(rows, tok, character_inputs=True)
            budgets[width] = {"training_examples": len(rows), "labels_per_epoch": sum(map(sum, valid)),
                              "active_prompt_tokens_per_epoch": sum(map(len, prompts))}
        assert budgets[6] == budgets[12]
        plan = pair_plan(tests[SPLIT], trainings[6], trainings[12], seed, False)
        result[seed] = {
            "holdout": sorted(heldout), "overlap_older_qwen_compound_train_inputs": len(heldout & old_training),
            "overlap_older_gemma_test_inputs": len(heldout & gemma_holdout),
            "overlap_shared_atomic_prompt_inputs": len(atomic_overlap),
            "budget": {**budgets[6], "updates_per_epoch": len(trainings[6]) // 32},
            "training_sha256": {width: fingerprint(rows) for width, rows in trainings.items()},
            "ordered_test_sha256": {split: fingerprint(rows) for split, rows in tests.items()},
            "heldout_rows": len(tests[SPLIT]), "pair_sha256": plan["pair_sha256"],
            "intervention_pairs": len(plan["pairs"]), "terminal_decodes_per_arm": len(plan["pairs"]) * len(CONDITIONS),
        }
        print(seed, {k: v for k, v in result[seed].items() if k != "holdout"}, flush=True)
        if len(result) == 2:
            break
    assert len(result) == 2
    output = {"splits": result, "rejected_for_atomic_prompt_overlap": rejected}
    Path("runs/terminal_mechanism/9_5_string_preflight.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
