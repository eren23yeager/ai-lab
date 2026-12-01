"""Paired finite-domain split of public string transformations."""
import hashlib
import itertools
from collections import Counter
from functools import lru_cache
from math import gcd

import numpy as np


SOURCE_REVISION = "dd9cd6608fa7dd9bd7ad59b9c98f6b07e24cafbd"
ALPHABET = "abceA1"
WIDTH = 6
OPS = 6


def shuffle(value):
    multiplier = next(n for n in range(3, 2 * len(value) + 4, 2) if gcd(n, len(value)) == 1)
    return "".join(value[i * multiplier % len(value)] for i in range(len(value)))


def rotate(value, count):
    count = count % len(value) if value else 0
    return value[count:] + value[:count]


def shift(value, offset):
    def letter(ch):
        base = ord("A" if ch.isupper() else "a")
        return chr((ord(ch) - base + offset) % 26 + base) if ch.isalpha() else ch

    return "".join(map(letter, value))


VOWEL_NUMBERS = str.maketrans(dict(zip("aeiouAEIOU", "1234512345")))
BANKS = (
    (
        ("rotate_left_1", lambda s: rotate(s, 1)),
        ("rotate_left_2", lambda s: rotate(s, 2)),
        ("rotate_left_3", lambda s: rotate(s, 3)),
        ("rotate_left_4", lambda s: rotate(s, 4)),
        ("reverse_chars", lambda s: s[::-1]),
        ("deterministic_shuffle", shuffle),
    ),
    (
        ("remove_vowels", lambda s: "".join(c for c in s if c.lower() not in "aeiou")),
        ("alternate_case", lambda s: "".join(c.upper() if i % 2 else c.lower()
                                               for i, c in enumerate(s))),
        ("shift_letters_1", lambda s: shift(s, 1)),
        ("shift_letters_2", lambda s: shift(s, 2)),
        ("compress_repeats", lambda s: "".join(c for i, c in enumerate(s) if i == 0 or c != s[i-1])),
        ("vowel_to_number", lambda s: s.translate(VOWEL_NUMBERS)),
    ),
    (
        ("sort_chars", lambda s: "".join(sorted(s))),
        ("reverse_chars", lambda s: s[::-1]),
        ("verify_even_length", lambda s: s if len(s) % 2 == 0 else s[:-1]),
        ("add_suffix_b", lambda s: s + "b"),
        ("add_suffix_c", lambda s: s + "c"),
        ("filter_nonalpha", lambda s: "".join(c for c in s if c.isalpha())),
    ),
)


def run(value, operators):
    states = []
    for stage, index in enumerate(operators):
        value = BANKS[stage][index][1](value)
        states.append(value)
    return tuple(states)


@lru_cache(maxsize=1)
def audit():
    domain = tuple("".join(x) for x in itertools.product(ALPHABET, repeat=5))
    triples = tuple(itertools.product(range(OPS), repeat=3))
    a, b, c = np.array(triples).T
    supports = {
        "block": (a // 3 ^ b // 3 ^ c // 3) == 0,
        "diffuse": (a + b + c) % OPS < 3,
    }
    for mask in supports.values():
        cube = mask.reshape((OPS,) * 3)
        assert all(np.all(cube.sum(axis=i) == 3) for i in range(3))
    classic = [[(name, function, [function(x) for x in domain])
                for name, function in stage] for stage in BANKS]

    def signature(output):
        return hashlib.sha256("|".join(output).encode()).hexdigest()

    all_short = {signature(domain)}
    for bank in classic:
        all_short.update(signature(y) for _, _, y in bank)
    for left, right in itertools.combinations(range(3), 2):
        for (_, _, y), (_, f, _) in itertools.product(classic[left], classic[right]):
            all_short.add(signature(map(f, y)))
    hashes = []
    for i, j, k in triples:
        f, g = BANKS[1][j][1], BANKS[2][k][1]
        hashes.append(signature(g(f(x)) for x in classic[0][i][2]))
    blocked = set(all_short)
    union = supports["block"] | supports["diffuse"]
    blocked.update(h for h, inside in zip(hashes, union) if inside)
    unseen = []
    for i, program in enumerate(triples):
        if not union[i] and hashes[i] not in blocked:
            unseen.append(program)
            blocked.add(hashes[i])
    return domain, triples, supports, unseen, len(set(hashes))


def source_inputs(seed, orbits):
    rng = np.random.default_rng(seed)
    if orbits == 12:
        letters = rng.permutation(list(ALPHABET))
        cohorts = [[letters[i] * 3 + letters[(i + offset) % len(letters)] * 2
                    for offset in shifts for i in range(len(letters))]
                   for shifts in ((1, 2), (3,))]
    else:
        groups = [a * 3 + b * 2 for a, b in itertools.permutations(ALPHABET, 2)]
        while True:
            order = rng.permutation(groups)
            if set("".join(order[:4])) == set(ALPHABET):
                break
        cohorts = (order[:4], order[4:6])
    train, test = ([value for group in subset
                    for value in sorted({"".join(x) for x in itertools.permutations(group)})]
                   for subset in cohorts)
    for _, f in BANKS[0]:
        assert {f(x) for x in train} == set(train)
    return train, test



def make_data(seed, orbits=4):
    source, test = source_inputs(seed, orbits)
    return build_data(seed, source, test, orbits)


def build_data(seed, source, test, orbits):
    domain, triples, supports, unseen, class_count = audit()
    union = supports["block"] | supports["diffuse"]
    common = supports["block"] & supports["diffuse"]
    observed = {tuple(run(x, p)[-1] for x in source)
                for p, included in zip(triples, union) if included}
    observed.add(tuple(source))
    observed.update(tuple(f(x) for x in source) for bank in BANKS for _, f in bank)
    for left, right in itertools.combinations(BANKS, 2):
        observed.update(tuple(g(f(x)) for x in source)
                        for (_, f), (_, g) in itertools.product(left, right))
    audit_unseen = unseen
    unseen = []
    for program in audit_unseen:
        fingerprint = tuple(run(x, program)[-1] for x in source)
        if fingerprint not in observed:
            unseen.append(program)
            observed.add(fingerprint)
    rows = {}
    local = {}
    available = [set(), set(), set()]
    for arm, support in supports.items():
        arm_triples = [p for p, s in zip(triples, support) if s]
        rows[arm] = [(x, tuple(BANKS[i][op][0] for i, op in enumerate(p)), run(x, p))
                     for p in arm_triples for x in source]
        counts = Counter()
        for p in arm_triples:
            for x in source:
                for i, prior in enumerate((x, *run(x, p)[:2])):
                    counts[i, p[i], prior] += 1
                    available[i].add(prior)
        local[arm] = [Counter({(op, x): n for (j, op, x), n in counts.items() if j == stage})
                      for stage in range(3)]
    atomic_rng = np.random.default_rng(42 + seed)
    atoms = []
    for stage, bank in enumerate(BANKS):
        available_states = sorted(available[stage])
        selected = atomic_rng.choice(available_states, min(32, len(available_states)), replace=False)
        atoms.extend((x, (name,), (function(x),)) for name, function in bank for x in selected)

    def eval_rows(program_list, inputs):
        return [(x, tuple(BANKS[i][op][0] for i, op in enumerate(p)), run(x, p))
                for p in program_list for x in inputs]

    shared_programs = [p for p, keep in zip(triples, common) if keep]
    evaluations = {
        "unseen": eval_rows(unseen, source),
        "unseen_new_input": eval_rows(unseen, test),
        "seen_new_input": eval_rows(shared_programs, test),
        "seen_training_input": eval_rows(shared_programs, source[:12]),
        "atoms_train": atoms,
    }
    if orbits == 12:
        trained_atoms = {(value, name[0]) for value, name, _ in atoms}
        evaluations["atoms_stage1_new_input"] = [
            (x, (name,), (f(x),)) for name, f in BANKS[0] for x in test
            if (x, name) not in trained_atoms
        ]
    distance = []
    for a, b in zip(local["block"], local["diffuse"]):
        assert a.total() == b.total()
        distance.append(sum(abs(a[key] - b[key]) for key in a.keys() | b.keys()) / (2 * a.total()))
    assert distance == [0.0, 0.0, 0.0]
    assert len(unseen) >= 10 and not set(source) & set(test)
    assert all(len(state) <= WIDTH
               for collection in list(rows.values()) + list(evaluations.values())
               for _, _, states in collection for state in states)
    metadata = {
        "seed": seed, "source_revision": SOURCE_REVISION, "programs": len(triples),
        "domain_size": len(domain), "semantic_classes": class_count,
        "train_programs": int(supports["block"].sum()), "common_unseen_classes": len(unseen),
        "common_seen_programs": len(shared_programs), "local_transition_tv": distance,
        "train_inputs": source, "heldout_inputs": test, "atom_rows": len(atoms),
        "train_orbits": orbits, "atomic_repetition": orbits // 4,
    }
    return {arm: dataset + atoms * (orbits // 4) for arm, dataset in rows.items()}, evaluations, metadata
