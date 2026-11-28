"""Compare two logging designs with equal per-position perturbation rates."""

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np


def main():
    seed = 20261128
    replicates = 2_000
    old_logs_per_cell = 5_000
    new_log_budget = 1_200
    alpha = 0.05
    remainder_bound = 0.025
    nuisance_probability = 0.25
    rng = np.random.default_rng(seed)

    positions = 6
    actions = np.array(list(itertools.product((0, 1), repeat=positions)))
    nuisance = actions[:, 2:]
    nuisance_mass = np.prod(
        np.where(nuisance, nuisance_probability, 1 - nuisance_probability), axis=1
    )
    same_pair = actions[:, 0] == actions[:, 1]
    policy_a = nuisance_mass * same_pair / 2
    policy_b = nuisance_mass * ~same_pair / 2
    np.testing.assert_allclose([policy_a.sum(), policy_b.sum()], [1, 1])
    np.testing.assert_allclose(policy_a @ actions, policy_b @ actions)
    contrast = policy_a - policy_b

    target_pair = (0, 1)
    designs = {
        "uniform_pairs": list(itertools.combinations(range(positions), 2)),
        "policy_aligned_matching": [(0, 1), (2, 3), (4, 5)],
    }
    marginals = {
        name: [sum(i in pair for pair in pairs) / len(pairs) for i in range(positions)]
        for name, pairs in designs.items()
    }
    np.testing.assert_allclose(list(marginals.values()), 2 / positions)

    # The four local means correspond to the baseline, each single replacement,
    # and their joint replacement, with all nuisance positions held at zero.
    base_action = np.zeros(positions, dtype=int)
    single_actions = np.eye(positions, dtype=int)[list(target_pair)]
    local_actions = np.vstack([base_action, single_actions, single_actions.sum(axis=0)])
    cell_indexes = local_actions @ (2 ** np.arange(positions - 1, -1, -1))
    old_cell_indexes = cell_indexes[:-1]
    pair_cell_index = cell_indexes[-1]
    main_reward = 0.45 + 0.008 * actions.sum(axis=1)
    pair_active = actions[:, 0] * actions[:, 1]
    in_model_residual = 0.12 * actions[:, 2] - 0.08 * actions[:, 3]
    violated_residual = -0.45 * nuisance.any(axis=1)
    local_support = actions.sum(axis=1) <= 2
    np.testing.assert_allclose(
        (pair_active * (in_model_residual - violated_residual))[local_support], 0
    )
    scenarios = {
        "positive": (0.25, in_model_residual),
        "negative": (-0.25, in_model_residual),
        "near_zero": (0.0, in_model_residual),
        "bound_violated": (0.25, violated_residual),
    }
    old_radius = math.sqrt(math.log(8 / alpha) / (2 * old_logs_per_cell))

    results = {}
    for name, pairs in designs.items():
        allocations = rng.multinomial(
            new_log_budget, np.full(len(pairs), 1 / len(pairs)), size=replicates
        )
        pair_counts = allocations[:, pairs.index(target_pair)]
        assert np.all(pair_counts > 0)
        pair_radius = np.sqrt(np.log(8 / alpha) / (2 * pair_counts))
        radius = 0.5 * (3 * old_radius + pair_radius) + remainder_bound
        results[name] = {
            "mean_target_pair_logs": float(pair_counts.mean()),
            "mean_interval_radius": float(radius.mean()),
            "scenarios": {},
        }
        for scenario, (pair_effect, residual) in scenarios.items():
            reward = main_reward + pair_active * (pair_effect + residual)
            assert np.all((reward >= 0) & (reward <= 1))
            true_gap = float(contrast @ reward)
            local_gap = 0.5 * (
                reward[pair_cell_index]
                - reward[old_cell_indexes[1]]
                - reward[old_cell_indexes[2]]
                + reward[old_cell_indexes[0]]
            )
            actual_remainder = float(true_gap - local_gap)
            assert (abs(actual_remainder) <= remainder_bound) == (
                scenario != "bound_violated"
            )

            old_means = rng.binomial(
                old_logs_per_cell, reward[old_cell_indexes], size=(replicates, 3)
            ) / old_logs_per_cell
            pair_means = rng.binomial(pair_counts, reward[pair_cell_index]) / pair_counts
            estimate = 0.5 * (
                pair_means - old_means[:, 1] - old_means[:, 2] + old_means[:, 0]
            )
            certified = np.abs(estimate) > radius
            wrong_direction = certified & (np.sign(estimate) != np.sign(true_gap))
            results[name]["scenarios"][scenario] = {
                "pair_effect": pair_effect,
                "true_policy_gap": true_gap,
                "true_gap_remainder": actual_remainder,
                "coverage_rate": float(np.mean(np.abs(estimate - true_gap) <= radius)),
                "certification_rate": float(certified.mean()),
                "wrong_direction_rate": float(wrong_direction.mean()),
            }

    summary = {
        "seed": seed,
        "replicates": replicates,
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "device": "cpu",
        "positions": positions,
        "old_logs_per_cell": old_logs_per_cell,
        "old_total_logs": old_logs_per_cell * len(old_cell_indexes),
        "new_log_budget": new_log_budget,
        "target_pair_zero_based": target_pair,
        "nuisance_probability": nuisance_probability,
        "nominal_coverage": 1 - alpha,
        "assumed_remainder_bound": remainder_bound,
        "positive_and_violated_worlds_agree_on_all_local_actions": True,
        "per_position_perturbation_probabilities": marginals,
        "logging_pairs_zero_based": designs,
        "results": results,
    }
    output_path = Path(__file__).resolve().parents[1] / "runs" / "1_3_slate_logging.json"
    output_path.parent.mkdir(exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(output_path)


if __name__ == "__main__":
    main()
