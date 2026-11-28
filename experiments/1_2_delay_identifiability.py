"""Test indistinguishable risk/clock changes and prompt label audits."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom, hypergeom


SEED, TRIALS, SIZE = 20261128, 16000, 600
ALPHA, NULL_RISK = 0.05, 0.10
BUDGETS = (0, 8, 16, 32, 64, 128)
SCENARIOS = {
    "stable": (0.10, (0.25, 0.70)),
    "risk_change": (0.20, (0.25, 0.70)),
    "clock_change": (0.10, (0.50, 0.56 / 0.90)),
}
OBSERVED_SEEDS = {"stable": 1, "risk_change": 2, "clock_change": 2}


def visible_distribution(risk, early):
    first = np.array([risk * early[0], (1 - risk) * early[1]])
    return np.r_[first, 1.0 - first.sum()]


def certificate(early_errors, pending, audited_errors, audit_count):
    # If population risk is <= NULL_RISK, at most this many latent errors
    # occur with probability >= 1-ALPHA/2. Use the remaining ALPHA/2 for
    # the finite-population error of the pending-sample audit.
    max_cohort_errors = int(binom.ppf(1 - ALPHA / 2, SIZE, NULL_RISK))
    max_pending_errors = max_cohort_errors - early_errors
    p_audit = hypergeom.sf(audited_errors - 1, pending,
                           max_pending_errors.clip(0, pending), audit_count)
    return (max_pending_errors < 0) | (p_audit <= ALPHA / 2)


def main():
    distributions = {name: visible_distribution(*scen) for name, scen in SCENARIOS.items()}
    assert np.allclose(distributions["risk_change"], distributions["clock_change"])
    weights = np.log(distributions["risk_change"] / distributions["stable"])
    validation = np.random.default_rng(SEED).multinomial(
        SIZE, distributions["stable"], size=50000
    )
    threshold = np.quantile(validation @ weights, 1 - ALPHA, method="higher")
    outcome = {}
    observations = {}
    for index, (name, (risk, _)) in enumerate(SCENARIOS.items()):
        rng = np.random.default_rng(SEED + 10 + index)
        probs = distributions[name]
        obs = np.random.default_rng(SEED + OBSERVED_SEEDS[name]).multinomial(
            SIZE, np.round(probs, 14), size=TRIALS
        )
        observations[name] = obs
        early_errors, early_correct, pending = obs.T
        pending_error_rate = (risk - probs[0]) / probs[2]
        pending_errors = rng.binomial(pending, pending_error_rate)
        results = {}
        for budget in BUDGETS:
            audited_pending = rng.hypergeometric(pending, SIZE - pending, budget)
            audited_early = budget - audited_pending
            audit_errors_pending = rng.hypergeometric(
                pending_errors, pending - pending_errors, audited_pending
            )
            audit_errors_early = rng.hypergeometric(early_errors, early_correct, audited_early)
            target_count = np.minimum(budget, pending)
            audit_errors_targeted = rng.hypergeometric(
                pending_errors, pending - pending_errors, target_count
            )
            audit_only_p = binom.sf(audit_errors_pending + audit_errors_early - 1,
                                    budget, NULL_RISK)
            methods = {
                "audit_only": audit_only_p <= ALPHA,
                "uniform_audit_and_arrivals": certificate(
                    early_errors, pending, audit_errors_pending, audited_pending
                ),
                "pending_audit_and_arrivals": certificate(
                    early_errors, pending, audit_errors_targeted, target_count
                ),
                "mature_labels": binom.sf(early_errors + pending_errors - 1, SIZE, NULL_RISK) <= ALPHA,
            }
            results[budget] = {method: float(rejected.mean()) for method, rejected in methods.items()}
        outcome[name] = {
            "risk": risk,
            "early_outcome_probabilities": probs.tolist(),
            "pending_error_rate": pending_error_rate,
            "natural_arrivals_likelihood_alarm": float((obs @ weights > threshold).mean()),
            "alarms_by_audit_budget": results,
        }
    assert np.array_equal(observations["risk_change"], observations["clock_change"])
    result = {
        "seed": SEED, "trials_per_scenario": TRIALS, "cohort_size": SIZE,
        "alpha": ALPHA, "early_age": 1, "maturity_age": 6, "scenarios": outcome,
    }
    Path("runs/1_2_delay_identifiability.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, details in outcome.items():
        print(name, details["natural_arrivals_likelihood_alarm"], details["alarms_by_audit_budget"])


if __name__ == "__main__":
    main()
