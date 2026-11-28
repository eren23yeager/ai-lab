"""Permutations, matched program supports and path counts for the composition study."""
import itertools

import numpy as np


STATES, OPS = 16, 8
BOS, QUERY, PAD = STATES + 3 * OPS + np.arange(3)
BITS = ((np.arange(STATES)[:, None] >> np.arange(4)) & 1)


def draw_tables(rng, family):
    if family == "permutation":
        return np.array([[rng.permutation(STATES) for _ in range(OPS)] for _ in range(3)])
    tables = []
    while len(tables) < 3 * OPS:
        matrix = rng.integers(0, 2, (4, 4))
        shift = rng.integers(0, 2, 4)
        values = ((BITS @ matrix + shift) % 2) @ (1 << np.arange(4))
        if np.unique(values).size == STATES:
            tables.append(values)
    return np.array(tables).reshape(3, OPS, STATES)


def generate(seed, family):
    rng = np.random.default_rng(seed)
    combinations = np.array(list(itertools.product(range(OPS), repeat=3)))
    a, b, c = combinations.T
    for attempt in itertools.count(1):
        tables = draw_tables(rng, family)
        first = tables[0, a]
        second = tables[1, b[:, None], first]
        third = tables[2, c[:, None], second]
        short = {tuple(range(STATES)), *map(tuple, tables.reshape(-1, STATES))}
        for left, right in itertools.combinations(range(3), 2):
            for transition in tables[left]:
                short.update(map(tuple, tables[right][:, transition]))
        if np.unique(third, axis=0).shape[0] == len(combinations) and short.isdisjoint(map(tuple, third)):
            break

    block = (a // 4 ^ b // 4 ^ c // 4) == 0
    diffuse = (a + b + c) % OPS < 4
    for support in (block, diffuse):
        assert all(
            np.all(support.reshape((OPS,) * 3).sum(axis=axis) == 4)
            for axis in range(3)
        )
    program = np.full((len(combinations), STATES, 9), PAD, dtype=np.int64)
    program[..., 0] = BOS
    program[..., 1] = np.arange(STATES)
    program[..., 2:5] = (combinations + STATES + OPS * np.arange(3))[:, None, :]
    program[..., 5] = QUERY
    program[..., 6:] = np.stack((first, second, third), axis=-1)
    atoms = np.full((3, OPS, STATES, 9), PAD, dtype=np.int64)
    atoms[..., 0] = BOS
    atoms[..., 1] = np.arange(STATES)
    atoms[..., 2] = (STATES + np.arange(3 * OPS)).reshape(3, OPS, 1)
    atoms[..., 5] = QUERY
    atoms[..., 8] = tables
    return program, atoms.reshape(-1, 9), block, diffuse, attempt


def witnesses(support):
    cube = support.reshape((OPS,) * 3).astype(np.int64)
    total = np.zeros_like(cube)
    for axis in range(3):
        view = np.moveaxis(cube, axis, 0)
        paths = view @ view.transpose(0, 2, 1) @ view
        total += np.moveaxis(paths, 0, axis)
    return total.ravel()


def axis_layouts():
    a, b, c = np.indices((OPS,) * 3)
    u = a // 2
    transposed = np.array([1, 0, 2, 3])[u]
    code = (np.where(b < 4, u, transposed) + b) % 4
    base = c // 2 == code
    assert all(np.all(base.sum(axis=axis) == 2) for axis in range(3))
    return tuple(np.swapaxes(base, 1, axis).ravel() for axis in range(3))
