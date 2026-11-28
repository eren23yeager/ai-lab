"""Verify exact short program completions under partial outcome observations."""
import itertools
import json
from pathlib import Path

import numpy as np

from stage_2_1_programs import OPS, STATES, axis_layouts, generate, witnesses


def completion_paths(support, unseen):
    paths, targets = [], []
    for unseen_id, flat in enumerate(np.flatnonzero(unseen)):
        target = np.unravel_index(flat, (OPS,) * 3)
        for left, right in itertools.combinations(range(3), 2):
            for first, second in itertools.product(range(OPS), repeat=2):
                across = list(target)
                across[left] = first
                along = list(target)
                along[right] = second
                diagonal = across.copy()
                diagonal[right] = second
                edges = np.ravel_multi_index(np.array([along, diagonal, across]).T, (OPS,) * 3)
                if support[edges].all():
                    paths.append(edges)
                    targets.append(unseen_id)
    return np.array(paths, dtype=int).reshape(-1, 3), np.array(targets, dtype=int)


def recovered(visible, paths, targets, truth):
    inverse = np.full_like(visible, -1)
    program, state = np.where(visible >= 0)
    inverse[program, visible[program, state]] = state
    z = visible[paths[:, 0]]
    m = inverse[paths[:, 1, None], z]
    y = visible[paths[:, 2, None], m]
    valid = (z >= 0) & (m >= 0) & (y >= 0)
    assert np.all(y[valid] == truth[targets][valid])
    success = np.zeros_like(truth, dtype=bool)
    np.logical_or.at(success, targets, valid)
    return success.mean()


def boundary_completion(tables, support, unseen, axis):
    shape = (OPS, OPS, OPS, STATES)
    moved = np.moveaxis(tables.reshape(shape), axis, 0).reshape(OPS, -1, STATES)
    exposed = np.moveaxis(support.reshape(shape[:-1]), axis, 0).reshape(OPS, -1)
    target = np.moveaxis(unseen.reshape(shape[:-1]), axis, 0).reshape(OPS, -1)
    relative = {}
    for left, right in itertools.permutations(range(OPS), 2):
        common = np.flatnonzero(exposed[left] & exposed[right])
        if common.size:
            context = common[0]
            p, q = moved[left, context], moved[right, context]
            relative[left, right] = np.argsort(p)[q] if axis == 0 else q[np.argsort(p)]
    potentials = {}
    component = np.full(OPS, -1)
    for root in range(OPS):
        if root in potentials:
            continue
        potentials[root] = np.arange(STATES)
        component[root] = root
        frontier = [root]
        for node in frontier:
            for neighbor in range(OPS):
                if neighbor in potentials or (node, neighbor) not in relative:
                    continue
                p = potentials[node]
                edge = relative[node, neighbor]
                potentials[neighbor] = p[edge] if axis == 0 else edge[p]
                component[neighbor] = root
                frontier.append(neighbor)

    solved = np.zeros_like(target)
    for index, context in zip(*np.where(target)):
        anchors = np.flatnonzero(exposed[:, context] & (component == component[index]))
        if not anchors.size:
            continue
        anchor = anchors[0]
        mapping = moved[anchor, context]
        p, q = potentials[anchor], potentials[index]
        prediction = mapping[np.argsort(p)[q]] if axis == 0 else q[np.argsort(p)[mapping]]
        np.testing.assert_array_equal(prediction, moved[index, context])
        solved[index, context] = True
    solved = np.moveaxis(solved.reshape(shape[:-1]), 0, axis)
    return solved.ravel()


def binary_core(block, diffuse):
    triples = list(itertools.product(range(OPS), repeat=3))
    words = [sum(1 << (axis * OPS + op) for axis, op in enumerate(t)) for t in triples]
    targets = [word for word, keep in zip(words, ~block & ~diffuse) if keep]

    def remainder(word, basis):
        while word and word.bit_length() in basis:
            word ^= basis[word.bit_length()]
        return word

    configs = {
        "block": (block, []),
        "diffuse": (diffuse, []),
        "block_one_atom": (block, [1 << 4]),
        "block_opposite_atom_pair": (block, [1, 1 << 4]),
        "block_one_unseen_full_program": (block, targets[:1]),
    }
    result = {}
    for arm, (support, extra) in configs.items():
        basis = {}
        for encoded in [word for word, keep in zip(words, support) if keep] + extra:
            residual = remainder(encoded, basis)
            if residual:
                basis[residual.bit_length()] = residual
        # Row-space membership is the criterion for estimating this output bit.
        result[arm] = {
            "rank": len(basis), "identifiable": sum(not remainder(word, basis) for word in targets),
        }
    return result


def main():
    reps, seed = 32, 20261128
    counts = (1, 2, 4, 8, 12, 16)
    rng = np.random.default_rng(seed)
    results = {}
    for family in ("permutation", "affine"):
        pooled = {}
        for world_seed in range(201, 207):
            world, _, block, diffuse, _ = generate(world_seed, family)
            tables = world[..., 8]
            unseen = ~block & ~diffuse
            orders = [rng.random(tables.shape).argsort(axis=1) for _ in range(reps)]
            for arm, support in (("block", block), ("diffuse", diffuse)):
                paths, targets = completion_paths(support, unseen)
                np.testing.assert_array_equal(
                    np.bincount(targets, minlength=int(unseen.sum())), witnesses(support)[unseen]
                )
                for count in counts:
                    fractions = []
                    for rank in orders:
                        visible = np.where(support[:, None] & (rank < count), tables, -1)
                        fractions.append(recovered(visible, paths, targets, tables[unseen]))
                    pooled.setdefault((arm, count), []).extend(fractions)
        results[family] = {
            arm: {
                count: round(float(np.mean(pooled[arm, count])), 8) for count in counts
            }
            for arm in ("block", "diffuse")
        }
        assert results[family]["block"][16] == 0 and results[family]["diffuse"][16] == 1
    layout = axis_layouts()
    axis_test = ~np.logical_or.reduce(layout)
    axis_coverage = []
    for seed_id in range(211, 215):
        world, _, _, _, _ = generate(seed_id, "permutation")
        for axis, mask in enumerate(layout):
            complete = (boundary_completion(world[..., 8], mask, axis_test, 0)
                        | boundary_completion(world[..., 8], mask, axis_test, 2))
            axis_coverage.append((seed_id, axis, float(complete[axis_test].mean())))
    assert all(value == int(axis != 1) for _, axis, value in axis_coverage)
    _, _, block, diffuse, _ = generate(201, "permutation")
    core = binary_core(block, diffuse)
    assert [arm["identifiable"] for arm in core.values()] == [0, 96, 0, 96, 96]
    result = {
        "central_bit_identifiability": core,
        "boundary_completion": axis_coverage, "axis_test_programs": int(axis_test.sum()),
        "seed": seed, "world_seeds": list(range(201, 207)), "repeats": reps,
        "states": STATES, "operators": OPS, "coverage": results,
    }
    Path("runs/composition/2_2_completion_paths.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
