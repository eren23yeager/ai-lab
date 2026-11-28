"""CPU controls for permutation composition.

Under the unfiltered random task prior, a held-out program label has zero
covariance with every individual training label. A fixed affine readout
therefore cannot beat uniform expected squared one-hot loss. The recovery
control uses only block-supported full maps and solves a simultaneous
conjugacy problem for the cross-block gauge.
"""

import itertools
import json
import math
import runpy
import sys
from collections import Counter, deque
from pathlib import Path

import numpy as np

from stage_2_1_programs import generate


def fixed_kernel(tasks, states, operators, triples):
    _, _, block, diffuse = tasks[0]
    unseen = ~(block | diffuse)
    # Put each atomic operator in its semantic slot, including atoms that
    # the sequence model reads in the first operator-token position.
    atom_inputs = np.full((3 * operators, 3), -1)
    indexes = np.arange(len(atom_inputs))
    atom_inputs[indexes, indexes // operators] = indexes % operators
    eye = np.eye(states)
    uniform = 1 / states
    truth = np.stack([multi[unseen, :, 8] for multi, _, _, _ in tasks])
    results = {}
    for arm, support in (("block", block), ("diffuse", diffuse)):
        train_inputs = np.concatenate((triples[support], atom_inputs))
        train_targets = np.stack([
            np.concatenate((multi[support, :, 8], atoms[:, 6].reshape(-1, states)))
            for multi, atoms, _, _ in tasks
        ])
        labels = eye[train_targets] - uniform
        train_matches = (train_inputs[:, None] == train_inputs[None, :]).sum(axis=-1)
        test_matches = (triples[unseen, None] == train_inputs[None, :]).sum(axis=-1)
        results[arm] = {}
        for degree in (1, 2, 3, 4, 6):
            # Every program has all input states and its centered labels sum
            # to zero across states. Only the state-contrast kernel survives.
            gram = (2 + train_matches)**degree - (1 + train_matches)**degree
            test_gram = (2 + test_matches)**degree - (1 + test_matches)**degree
            system = gram + np.eye(len(gram)) * 1e-6
            weights = np.linalg.solve(system, test_gram.T).T
            train_weights = np.linalg.solve(system, gram).T
            prediction = uniform + np.einsum("kt,ntsY->nksY", weights, labels)
            fitted = uniform + np.einsum("kt,ntsY->nksY", train_weights, labels)
            loss = np.sum((eye[truth] - prediction)**2, axis=-1)
            results[arm][str(degree)] = {
                "unseen_accuracy": float(np.mean(truth == prediction.argmax(axis=-1))),
                "unseen_squared_one_hot_loss": float(loss.mean()),
                "training_accuracy": float(np.mean(train_targets == fitted.argmax(axis=-1))),
                "largest_test_coefficient_l1": float(np.abs(weights).sum(axis=1).max()),
                "per_seed_unseen_accuracy": np.mean(
                    truth == prediction.argmax(axis=-1), axis=(1, 2)
                ).tolist(),
                "per_seed_unseen_squared_one_hot_loss": loss.mean(axis=(1, 2)).tolist(),
            }
    return results


def simultaneous_conjugates(source, target):
    states = len(source[0])

    def complete(partial):
        unassigned = np.flatnonzero(partial < 0)
        if not len(unassigned):
            yield partial
            return
        start = unassigned[0]
        for image in sorted(set(range(states)) - set(partial)):
            trial = partial.copy()
            trial[start] = image
            queue = deque([start])
            valid = True
            while queue and valid:
                point = queue.popleft()
                for left, right in zip(source, target):
                    dest, expected = left[point], right[trial[point]]
                    if trial[dest] < 0 and expected not in trial:
                        trial[dest] = expected
                        queue.append(dest)
                    elif trial[dest] != expected:
                        valid = False
                        break
            if valid:
                yield from complete(trial)

    yield from complete(np.full(states, -1))


def recover_block(observed, triples, operators):
    base = observed[0, 0, 0]
    identity = np.arange(len(base))
    split = operators // 2
    opposite = observed[split, 0, split]
    # In the gauge A_0=C_0=I the low-b slices give T_b=B_b and V_b=C B_b A.
    # Then V_b V_0^-1 is conjugate to T_b T_0^-1 by C.
    source = [observed[0, b, 0][np.argsort(base)] for b in range(1, split)]
    target = [observed[split, b, split][np.argsort(opposite)] for b in range(1, split)]
    candidates = []
    conjugator_count = 0
    for c_cross in simultaneous_conjugates(source, target):
        conjugator_count += 1
        a_cross = np.argsort(c_cross[base])[opposite]
        b_high = [
            np.argsort(c_cross)[observed[0, b, split]] for b in range(split, operators)
        ]
        if any(
            not np.array_equal(table[a_cross], observed[split, b, 0])
            for b, table in enumerate(b_high, start=split)
        ):
            continue
        a_tables, c_tables = [], []
        for index in range(operators):
            is_high = index >= split
            rep = split if is_high else 0
            anchor = observed[rep, 0, rep]
            a_rep, c_rep = (a_cross, c_cross) if is_high else (identity, identity)
            a_tables.append(a_rep[np.argsort(anchor)[observed[index, 0, rep]]])
            c_tables.append(observed[rep, 0, index][np.argsort(anchor)[c_rep]])
        b_tables = [observed[0, b, 0] for b in range(split)] + b_high
        candidates.append(
            np.array([c_tables[c][b_tables[b][a_tables[a]]] for a, b, c in triples])
        )
    return conjugator_count, candidates


def count_recoveries(maps, triples, block, operators):
    conjugators, solutions = Counter(), Counter()
    recovered = 0
    for truth in maps:
        observed = dict(zip(map(tuple, triples[block]), truth[block]))
        count, predictions = recover_block(observed, triples, operators)
        conjugators[count] += 1
        solutions[len(predictions)] += 1
        recovered += int(len(predictions) == 1 and np.array_equal(predictions[0], truth))
    return {
        "low_b_conjugator_count_histogram": dict(conjugators),
        "all_block_solution_count_histogram": dict(solutions),
        "whole_program_table_recoveries": recovered,
    }


def main():
    directory = Path(__file__).resolve().parent
    implementation = runpy.run_path(str(directory / "1_1_composition_support.py"))
    make_task = implementation["make_task"]
    states, operators = implementation["STATES"], implementation["OPERATORS"]
    triples = np.array(list(itertools.product(range(operators), repeat=3)))
    kernel_seeds = list(range(101, 109))
    recovery_seeds = [11, 22, 33, 44, 55, 66, 77, 88] + kernel_seeds
    tasks = [make_task(seed) for seed in recovery_seeds]
    block = tasks[0][2]
    recovery_probes = list(range(10000, 10500))
    additional_maps = []
    a, b, c = triples.T
    for seed in recovery_probes:
        rng = np.random.default_rng(seed)
        tables = np.array([[rng.permutation(states) for _ in range(operators)] for _ in range(3)])
        additional_maps.append(tables[2, c[:, None], tables[1, b[:, None], tables[0, a]]])
    recovery_pilot = count_recoveries(
        [multi[:, :, 8] for multi, _, _, _ in tasks], triples, block, operators
    )
    recovery_extra = count_recoveries(additional_maps, triples, block, operators)
    current_seeds = list(range(201, 207))
    current = {}
    for family in ("permutation", "affine"):
        worlds = [generate(seed, family) for seed in current_seeds]
        current[family] = count_recoveries(
            [data[..., 8] for data, _, _, _, _ in worlds], triples, worlds[0][2], operators
        )
    programs = len(triples)
    shorter_count = 1 + 3 * operators + 3 * operators**2
    summary = {
        "device": "cpu",
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "states": states,
        "operators_per_position": operators,
        "unfiltered_signature_collision_probability_upper_bound": (
            math.comb(programs, 2) + programs * shorter_count
        ) / math.factorial(states),
        "kernel_prior": {
            "kernel": "(1 + matching operator slots + matching input state)**degree",
            "ridge": 1e-6,
            "atom_alignment": "semantic operator slot",
            "uniform_squared_one_hot_loss": 1 - 1 / states,
            "seeds": kernel_seeds,
            "results": fixed_kernel(tasks[-len(kernel_seeds):], states, operators, triples),
        },
        "global_recovery": {
            "observed_block_programs": int(block.sum()),
            "atomic_labels_used": False,
            "pilot_seeds": recovery_seeds,
            "pilot": recovery_pilot,
            "unfiltered_additional_seed_start_inclusive": recovery_probes[0],
            "unfiltered_additional_seed_stop_exclusive": recovery_probes[-1] + 1,
            "unfiltered_additional": recovery_extra,
            "matched_stage2_seeds": current_seeds,
            "matched_stage2_by_family": current,
        },
    }
    path = directory.parent / "runs" / "composition" / "2_3_fixed_kernel_and_global_recovery.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
