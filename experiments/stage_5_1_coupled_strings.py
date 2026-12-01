"""Matched input support on a common semantic program and input holdout."""
import itertools
from collections import Counter

import numpy as np

from stage_4_1_string_programs import ALPHABET, build_data


def coupled_inputs(seed):
    letters = list(np.random.default_rng(seed).permutation(list(ALPHABET)))

    def orbit(offset):
        inputs = []
        for i, ch in enumerate(letters):
            other = letters[(i + offset) % len(letters)]
            inputs.extend(sorted({"".join(p) for p in itertools.permutations(ch * 3 + other * 2)}))
        return inputs

    return orbit(1), orbit(2), orbit(3)


def make_coupled_data(seed, orbits):
    small, extra, heldout = coupled_inputs(seed)
    a = build_data(seed, small, heldout, 6)
    b = build_data(seed, small + extra, heldout, 12)
    a_train, a_eval, a_meta = a
    b_train, b_eval, b_meta = b
    a_names, b_names = ({row[1] for row in test["unseen_new_input"]} for test in (a_eval, b_eval))
    common = a_names & b_names
    assert len(common) >= 10
    shared_atoms = a_eval["atoms_train"]
    assert len(shared_atoms) == a_meta["atom_rows"] == b_meta["atom_rows"] == 576
    assert Counter("".join(small) * 2) == Counter("".join(small + extra))
    assert len(small) == len(extra) == len(heldout) == 60
    assert len(set(small + extra + heldout)) == 180

    if orbits == 6:
        data = {arm: rows[:-len(shared_atoms)] * 2 + shared_atoms * 3 for arm, rows in a_train.items()}
        meta = a_meta
    else:
        data = {arm: rows[:-3 * len(shared_atoms)] + shared_atoms * 3 for arm, rows in b_train.items()}
        meta = b_meta
    tests = a_eval.copy()
    for split in ("unseen", "unseen_new_input"):
        tests[split] = [row for row in a_eval[split] if row[1] in common]
    stored = {(value, ops) for value, ops, _ in shared_atoms}
    tests["atoms_stage1_new_input"] = [
        row for row in b_eval["atoms_stage1_new_input"] if row[:2] not in stored
    ]
    meta.update({
        "coupled": True, "common_unseen_classes": len(common),
        "common_test_programs": sorted(common), "atomic_repetition": 3,
        "compound_repetition": 12 // orbits,
    })
    assert all(len(rows) == 14688 for rows in data.values())
    return data, tests, meta
