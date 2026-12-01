"""Select model-independent test pairs for the terminal-state intervention."""
from collections import defaultdict
from importlib import import_module

import numpy as np

from stage_4_1_string_programs import BANKS as STRING_BANKS
from stage_6_1_list_programs import BANKS as LIST_BANKS, SYMBOLS, encode


coverage = import_module("8_1_analyze_coverage_replication")
SPLIT = coverage.SPLIT
fingerprint = coverage.fingerprint
CONDITIONS = {
    "gold_recipient": (0, 0, 0),
    "replace_second": (0, 0, 1),
    "replace_context": (1, 0, 0),
    "transplant_prefix": (0, 1, 1),
    "gold_donor": (1, 1, 1),
}


def terminal_output(operator, state, list_domain):
    if list_domain:
        values = {symbol: value for value, symbol in SYMBOLS.items()}
        fn = {entry[0]: entry[1] for entry in LIST_BANKS[-1]}[operator]
        return encode(fn(tuple(values[symbol] for symbol in state)))
    return dict(STRING_BANKS[-1])[operator](state)


def pair_plan(rows, narrow, wide, seed, list_domain):
    seen = coverage.observed_transitions(narrow) | coverage.observed_transitions(wide)
    by_program = defaultdict(list)
    by_type = defaultdict(list)
    types = {}
    for i, (value, ops, states) in enumerate(rows):
        if (ops[-1], states[1]) not in seen:
            key = (ops, tuple(sorted(value)), len(states[1]), len(states[-1]))
            types[i] = key
            by_type[key].append(i)
            by_program[ops].append(i)

    rng = np.random.default_rng(96200 + seed)
    pairs = []
    eligible = 0
    for indexes in by_program.values():
        candidates = {i: [j for j in by_type[types[i]] if rows[j][2][-1] != rows[i][2][-1]]
                      for i in indexes}
        pool = [i for i, donors in candidates.items() if donors]
        eligible += len(pool)
        selected = sorted(rng.choice(pool, min(16, len(pool)), replace=False).tolist())
        for i in selected:
            j = int(rng.choice(candidates[i]))
            outputs = [terminal_output(rows[k][1][-1], rows[k][2][1], list_domain) for k in (i, j)]
            assert outputs == [rows[i][2][-1], rows[j][2][-1]] and outputs[0] != outputs[1]
            pairs.append({"recipient_index": i, "donor_index": j, "terminal_outputs": outputs})
    assert pairs
    return {"sampling_seed": 96200 + seed, "eligible_recipients": eligible,
            "pair_sha256": fingerprint(pairs), "pairs": pairs}
