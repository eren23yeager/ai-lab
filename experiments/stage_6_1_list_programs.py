"""Controlled recombination of public DeepCoder list transformations."""
import itertools
import operator
from collections import Counter
from functools import lru_cache

import numpy as np


SOURCE_REVISION = "215d34f3e54ac2151a866002fdbe6243a6a04631"
ALPHABET = (-3, -2, -1, 1, 2, 3)
SYMBOLS = dict(zip(range(-24, 25), "ABCDEFGHIJKLMNOPQRSTUVWX0123456789abcdefghijklmno", strict=True))


def scan(function, values):
    return tuple(itertools.accumulate(values, function))


BANKS = (
    (
        ("map_add_one", lambda xs: tuple(x + 1 for x in xs), "Map", "(+1)"),
        ("map_subtract_one", lambda xs: tuple(x - 1 for x in xs), "Map", "(-1)"),
        ("map_double", lambda xs: tuple(2 * x for x in xs), "Map", "(*2)"),
        ("map_floor_half", lambda xs: tuple(x // 2 for x in xs), "Map", "(/2)"),
        ("map_negate", lambda xs: tuple(-x for x in xs), "Map", "(*(-1))"),
        ("scan_minimum", lambda xs: scan(min, xs), "Scanl1", "(min)"),
    ),
    (
        ("reverse_list", lambda xs: xs[::-1], "Reverse", None),
        ("sort_list", lambda xs: tuple(sorted(xs)), "Sort", None),
        ("keep_positive", lambda xs: tuple(x for x in xs if x > 0), "Filter", "(>0)"),
        ("keep_negative", lambda xs: tuple(x for x in xs if x < 0), "Filter", "(<0)"),
        ("keep_even", lambda xs: tuple(x for x in xs if x % 2 == 0), "Filter", "(%2==0)"),
        ("keep_odd", lambda xs: tuple(x for x in xs if x % 2 == 1), "Filter", "(%2==1)"),
    ),
    (
        ("scan_add", lambda xs: scan(operator.add, xs), "Scanl1", "(+)"),
        ("scan_subtract", lambda xs: scan(operator.sub, xs), "Scanl1", "(-)"),
        ("scan_maximum", lambda xs: scan(max, xs), "Scanl1", "(max)"),
        ("scan_minimum", lambda xs: scan(min, xs), "Scanl1", "(min)"),
        ("take_first_two", lambda xs: xs[:2], "Take", 2),
        ("drop_first_two", lambda xs: xs[2:], "Drop", 2),
    ),
)


def encode(values):
    return "".join(SYMBOLS[x] for x in values)


def inputs_by_support(seed):
    values = np.random.default_rng(seed).permutation(ALPHABET).tolist()
    groups = []
    for shift in (2, 3, 4):
        group = []
        for i, value in enumerate(values):
            xs = (value, value, values[(i + 1) % 6], values[(i + shift) % 6])
            group.extend(sorted(set(itertools.permutations(xs))))
        groups.append(group)
    narrow, extra, heldout = groups
    assert all(len(g) == len(set(g)) == 72 for g in groups)
    assert len(set(narrow + extra + heldout)) == 216
    assert Counter(itertools.chain.from_iterable(narrow * 2)) == Counter(itertools.chain.from_iterable(narrow + extra))
    return narrow, extra, heldout


@lru_cache(maxsize=1)
def executions():
    domain = tuple(itertools.product(ALPHABET, repeat=4))
    ops = tuple(tuple(entry[1] for entry in bank) for bank in BANKS)
    first = [{xs: fn(xs) for xs in domain} for fn in ops[0]]
    second = [{xs: fn(xs) for row in first for xs in set(row.values())} for fn in ops[1]]
    third = [{xs: fn(xs) for row in second for xs in set(row.values())} for fn in ops[2]]
    triples = tuple(itertools.product(range(6), repeat=3))
    compound = {}
    for i, j, k in triples:
        states = {}
        for xs in domain:
            one = first[i][xs]
            two = second[j][one]
            states[xs] = (one, two, third[k][two])
        compound[i, j, k] = states
    functions = sum(ops, ())
    short = [{xs: xs for xs in domain}]
    short.extend({xs: fn(xs) for xs in domain} for fn in functions)
    short.extend({xs: right(left(xs)) for xs in domain}
                 for left, right in itertools.product(functions, repeat=2))
    return domain, triples, compound, short


def make_list_data(seed, orbits, program_offset=0):
    narrow, extra, heldout = inputs_by_support(seed)
    wide = narrow + extra
    domain, triples, compound, short = executions()
    training = [p for p in triples if (sum(p) + program_offset) % 6 < 3]
    scopes = (domain, narrow, heldout)
    blocked = [{tuple(row[xs] for xs in scope) for row in short}
               | {tuple(compound[p][xs][-1] for xs in scope) for p in training} for scope in scopes]
    novel = []
    for p in triples:
        signatures = [tuple(compound[p][xs][-1] for xs in scope) for scope in scopes]
        if all(len(set(signature)) >= 2 and signature not in found
               for signature, found in zip(signatures, blocked, strict=True)):
            novel.append(p)
            for signature, found in zip(signatures, blocked, strict=True):
                found.add(signature)
    assert len(novel) >= 8 and len(training) == 108

    def rows(programs, inputs):
        return [(encode(xs), tuple(BANKS[i][index][0] for i, index in enumerate(p)),
                 tuple(encode(state) for state in compound[p][xs])) for p in programs for xs in inputs]

    rng = np.random.default_rng(4700 + seed)
    heldout_set = set(heldout)
    atoms = []
    for stage, bank in enumerate(BANKS):
        pools = (xs if stage == 0 else compound[p][xs][stage - 1] for p in training for xs in narrow)
        candidates = sorted(set(pools) - heldout_set)
        for ix in rng.choice(len(candidates), 32, replace=False):
            xs = candidates[ix]
            atoms.extend((encode(xs), (name,), (encode(fn(xs)),)) for name, fn, _, _ in bank)
    source = narrow if orbits == 6 else wide
    dataset = rows(training, source) * (12 // orbits) + atoms * 3
    tests = {
        "unseen": rows(novel, narrow),
        "unseen_new_input": rows(novel, heldout),
        "seen_new_input": rows(training, heldout),
        "seen_training_input": rows(training, narrow[:12]),
        "atoms_train": atoms,
    }
    assert len(dataset) == 17280
    assert not {row[0] for row in dataset} & set(map(encode, heldout))
    metadata = {
        "seed": seed, "source_revision": SOURCE_REVISION, "domain_size": len(domain),
        "train_programs": len(training), "test_programs": len(novel), "train_orbits": orbits,
        "train_inputs": list(map(encode, source)), "heldout_inputs": list(map(encode, heldout)),
        "atom_rows": len(atoms), "compound_repetition": 12 // orbits, "atomic_repetition": 3,
    }
    return {"diffuse": dataset}, tests, metadata
