"""Typed, balanced and irreversible compositions on small bit vectors."""
import itertools

import numpy as np


WIDTHS = (5, 4, 3, 2)
OPS = 8
STATE_COUNT = 1 << WIDTHS[0]
BOS, QUERY, PAD = STATE_COUNT + 3 * OPS + np.arange(3)


def execute(values, width, program):
    rotation, offset, multiplier, shift = program
    mask = (1 << width) - 1
    rotated = ((values << rotation) | (values >> (width - rotation))) & mask
    mixed = ((rotated + offset) * multiplier) & mask
    return (mixed ^ (mixed >> shift)) >> 1


def operator_bank(rng, width):
    values = np.arange(1 << width)
    programs = []
    seen = set()
    while len(programs) < OPS:
        program = (
            int(rng.integers(0, width)),
            int(rng.integers(1 << width)),
            int(rng.integers(1 << (width - 1))) * 2 + 1,
            int(rng.integers(1, width)),
        )
        signature = tuple(execute(values, width, program))
        if signature not in seen:
            seen.add(signature)
            programs.append(program)
    tables = np.stack([execute(values, width, p) for p in programs])
    assert all(np.all(np.bincount(table, minlength=1 << (width - 1)) == 2) for table in tables)
    return programs, tables


def generate(seed):
    rng = np.random.default_rng(seed)
    combinations = np.array(list(itertools.product(range(OPS), repeat=3)))
    a, b, c = combinations.T
    supports = {
        "block": (a // 4 ^ b // 4 ^ c // 4) == 0,
        "diffuse": (a + b + c) % OPS < 4,
    }
    for attempt in itertools.count(1):
        banks = [operator_bank(rng, width) for width in WIDTHS[:-1]]
        tables = [table for _, table in banks]
        first = tables[0][a]
        second = tables[1][b[:, None], first]
        third = tables[2][c[:, None], second]
        if np.unique(third, axis=0).shape[0] == len(combinations):
            break

    for support in supports.values():
        assert all(np.all(support.reshape((OPS,) * 3).sum(axis=k) == 4) for k in range(3))
        for step, states in enumerate((np.broadcast_to(np.arange(STATE_COUNT), first.shape),
                                       first, second)):
            cardinality = 1 << WIDTHS[step]
            keys = combinations[support, step, None] * cardinality + states[support]
            counts = np.bincount(keys.ravel(), minlength=OPS * cardinality)
            assert np.all(counts == STATE_COUNT * 32 // cardinality)

    rows = np.full((len(combinations), STATE_COUNT, 9), PAD, dtype=np.int64)
    rows[..., 0] = BOS
    rows[..., 1] = np.arange(STATE_COUNT)
    rows[..., 2:5] = (combinations + STATE_COUNT + OPS * np.arange(3))[:, None, :]
    rows[..., 5] = QUERY
    rows[..., 6:] = np.stack((first, second, third), axis=-1)

    atoms = []
    for step, table in enumerate(tables):
        atomic = np.full((OPS, table.shape[1], 9), PAD, dtype=np.int64)
        atomic[..., 0] = BOS
        atomic[..., 1] = np.arange(table.shape[1])
        atomic[..., 2 + step] = (STATE_COUNT + OPS * step + np.arange(OPS))[:, None]
        atomic[..., 5] = QUERY
        atomic[..., 6 + step] = table
        atoms.append(atomic.reshape(-1, 9))
    programs = [program for program, _ in banks]
    return rows, np.concatenate(atoms), supports, tables[-1], programs, attempt
