"""Run every measurement and return one JSON-shaped payload. Measurements only, no verdicts.

Nothing in here decides that an algorithm is good. It records relative errors, ulp errors,
fitted exponents with their R-squared, condition numbers, bit patterns and counts. The reading of
those numbers happens on the published page and in the README, where it can be argued with.

Two profiles, one code path. `PUBLISHED` is what goes on the page and takes about half a minute.
`FAST` is the same measurements over a smaller sweep, and it is what the sabotage suite moves,
because that suite runs the whole pipeline once per attack. Running a different code path under
sabotage than in publication would mean the suite guards code that nobody ships.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Sequence

from . import associativity, bits, cancellation, datasets, exact, growth, summation


class Profile:
    """The size of a run. Every number below appears in the output, so a fingerprint that moved
    because the sweep changed is distinguishable from one that moved because the code changed."""

    __slots__ = ("name", "sizes", "trials", "datasets", "condition_n", "condition_targets",
                 "permutation_n", "permutation_orders", "ordering_n", "spread_datasets")

    def __init__(self, name, sizes, trials, dataset_names, condition_n, condition_targets,
                 permutation_n, permutation_orders, ordering_n, spread_datasets):
        self.name = name
        self.sizes = tuple(sizes)
        self.trials = trials
        self.datasets = tuple(dataset_names)
        self.condition_n = condition_n
        self.condition_targets = tuple(condition_targets)
        self.permutation_n = permutation_n
        self.permutation_orders = permutation_orders
        self.ordering_n = ordering_n
        self.spread_datasets = tuple(spread_datasets)

    def as_dict(self) -> dict:
        return {slot: list(getattr(self, slot)) if isinstance(getattr(self, slot), tuple)
                else getattr(self, slot) for slot in self.__slots__}


ALL_DATASETS = ("uniform", "loguniform", "cancelling", "cancelling_wide", "harmonic",
                "alternating")

PUBLISHED = Profile(
    name="published",
    sizes=[2 ** k for k in range(7, 19)],
    trials=9,
    dataset_names=ALL_DATASETS,
    condition_n=4096,
    condition_targets=[1e0, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12],
    permutation_n=1000,
    permutation_orders=500,
    ordering_n=4096,
    spread_datasets=("uniform", "loguniform", "cancelling_wide"),
)

FAST = Profile(
    name="fast",
    sizes=[2 ** k for k in range(5, 12)],
    trials=3,
    dataset_names=ALL_DATASETS,
    condition_n=512,
    condition_targets=[1e0, 1e-4, 1e-8, 1e-12],
    permutation_n=120,
    permutation_orders=48,
    ordering_n=256,
    spread_datasets=("uniform", "loguniform", "cancelling_wide"),
)

PROFILES = {profile.name: profile for profile in (PUBLISHED, FAST)}


def _measure_one(values: Sequence[float]) -> dict:
    """Every algorithm against the one exact reference for this input.

    The reference is computed once. Computing it per algorithm would be the same number, and
    computing it per algorithm from that algorithm's own output would be the mistake this whole
    project is about.
    """
    reference = exact.exact_sum(values)
    if reference == 0:
        raise ValueError("an input summing to exactly zero has no relative error; the datasets "
                         "in datasets.py are built so this cannot happen, so something changed")
    out = {
        "condition": exact.condition_number(values),
        "exact_representable": Fraction(exact.to_nearest_double(reference)) == reference,
        "algorithms": {},
    }
    for name, function in summation.ALGORITHMS.items():
        total = function(values)
        out["algorithms"][name] = {
            "relative": exact.relative_error(total, reference),
            "ulps": exact.ulp_error(total, reference),
            "bit_exact": Fraction(total) == reference,
        }
    return out


def growth_sweep(profile: Profile) -> dict:
    """Relative error against n, per dataset, per algorithm, with the fitted exponent."""
    out = {}
    for name in profile.datasets:
        seeded = datasets.DATASETS[name][1]
        trials = profile.trials if seeded else 1
        per_size = []
        for n in profile.sizes:
            cells = [_measure_one(datasets.generate(name, n, trial)) for trial in range(trials)]
            per_size.append({
                "n": n,
                "condition": growth.rms([cell["condition"] for cell in cells]),
                "exact_representable": sum(cell["exact_representable"] for cell in cells),
                "algorithms": {
                    algorithm: {
                        "relative": growth.rms([c["algorithms"][algorithm]["relative"]
                                                for c in cells]),
                        "ulps": growth.rms([c["algorithms"][algorithm]["ulps"] for c in cells]),
                        "bit_exact": sum(c["algorithms"][algorithm]["bit_exact"] for c in cells),
                    }
                    for algorithm in summation.ALGORITHMS
                },
            })

        algorithms = {}
        for algorithm in summation.ALGORITHMS:
            errors = [row["algorithms"][algorithm]["relative"] for row in per_size]
            ulps = [row["algorithms"][algorithm]["ulps"] for row in per_size]
            record = {
                "relative": errors,
                "ulps": ulps,
                "max_ulps": max(ulps),
                "bit_exact_cells": sum(row["algorithms"][algorithm]["bit_exact"]
                                       for row in per_size),
                "cells": len(profile.sizes) * trials,
                "growth_ratio": growth.growth_ratio(errors),
            }
            if algorithm in summation.FITTED:
                record["fit"] = _fit_or_reason(profile.sizes, errors)
            algorithms[algorithm] = record

        out[name] = {
            "description": datasets.DATASETS[name][2],
            "seeded": seeded,
            "trials": trials,
            "sizes": list(profile.sizes),
            "condition": [row["condition"] for row in per_size],
            "exact_representable": [row["exact_representable"] for row in per_size],
            "instances": len(profile.sizes) * trials,
            "algorithms": algorithms,
        }
    return out


def _fit_or_reason(xs: Sequence[float], errors: Sequence[float]) -> dict:
    """A fit, or a recorded reason there is none. Never a fabricated exponent.

    An algorithm that is exactly right at every size has no growth curve to fit, and the honest
    output for that is the fact that it was exactly right, not an exponent of zero derived from
    a substituted floor value.
    """
    try:
        return growth.fit_power_law([int(x) for x in xs], errors).as_dict()
    except ValueError as error:
        return {"exponent": None, "reason": str(error).split(".")[0],
                "zero_points": sum(1 for e in errors if e <= 0.0)}


def condition_sweep(profile: Profile) -> dict:
    """Hold n fixed and vary how much the sum cancels. Error against the condition number.

    This separates the two things that make summation inaccurate. The growth sweep varies n with
    the conditioning fixed; this one varies the conditioning with n fixed. Reporting only the
    first would let an algorithm's sensitivity to cancellation hide inside its size curve.
    """
    n = profile.condition_n
    kappas, rows = [], {name: [] for name in summation.ALGORITHMS}
    for target in profile.condition_targets:
        cells = [_measure_one(datasets.cancelling_wide(n, trial, target))
                 for trial in range(profile.trials)]
        kappas.append(growth.rms([cell["condition"] for cell in cells]))
        for name in summation.ALGORITHMS:
            rows[name].append(growth.rms([cell["algorithms"][name]["relative"] for cell in cells]))

    algorithms = {}
    for name, errors in rows.items():
        record = {"relative": errors}
        if name in summation.FITTED:
            record["fit"] = _fit_or_reason([int(round(k)) for k in kappas], errors)
        algorithms[name] = record
    return {
        "n": n,
        "dataset": "cancelling_wide",
        "targets": list(profile.condition_targets),
        "condition": kappas,
        "trials": profile.trials,
        "algorithms": algorithms,
    }


def cancellation_facts() -> dict:
    """Profile independent: these sweeps are a few hundred operations and always run in full."""
    return {
        "one_plus_x": cancellation.one_plus_x_minus_one(),
        "quadratic": cancellation.quadratic_sweep(),
        "collapse": cancellation.discriminant_collapse_point(),
        "classic": cancellation.the_classic(),
        "reference_digits": cancellation.REFERENCE_DIGITS,
    }


def associativity_facts(profile: Profile) -> dict:
    return {
        "three_element": associativity.three_element_case(),
        "spreads": [associativity.permutation_spread(name, profile.permutation_n,
                                                    profile.permutation_orders)
                    for name in profile.spread_datasets],
        "ordering": [associativity.ordering_rules(name, profile.ordering_n, profile.trials)
                     for name in profile.spread_datasets],
        "kahan_vs_neumaier": associativity.kahan_versus_neumaier(),
    }


def self_checks(profile: Profile) -> dict:
    """Checks on the ground truth itself, run every time and reported as numbers.

    The exact reference is the one thing in this project that nothing else can catch being
    wrong, so it is checked three ways: against `math.fsum`, whose correct rounding is a
    documented guarantee; against the slow Fraction summation, which shares no code with the fast
    integer path; and against the platform assertions in `bits`.
    """
    fsum_disagreements, fraction_disagreements, checked = 0, 0, 0
    for name in profile.datasets:
        for n in (profile.sizes[0], profile.sizes[len(profile.sizes) // 2], profile.sizes[-1]):
            values = datasets.generate(name, n, 0)
            agreed, _, _ = exact.check_fsum_agrees(values)
            fsum_disagreements += not agreed
            fraction_disagreements += exact.exact_sum(values) != exact.slow_exact_sum(values)
            checked += 1

    # Every dataset in the sweep has a positive total, so nothing above would notice a relative
    # error computed against a signed reference rather than a magnitude. This runs the one case
    # that would: an input whose exact total is negative. A relative error is a distance and can
    # never be below zero, and the count of times it was is a number in the fingerprint rather
    # than an assertion buried in a test.
    negative_total = datasets.cancelling_wide(profile.sizes[0], 0, -1e-6)
    negative_reference = exact.exact_sum(negative_total)
    negative_errors = sum(
        1 for function in summation.ALGORITHMS.values()
        if exact.relative_error(function(negative_total), negative_reference) < 0.0)

    return {
        "instances_checked": checked,
        "fsum_disagreements": fsum_disagreements,
        "fraction_path_disagreements": fraction_disagreements,
        "negative_total_is_negative": float(negative_reference) < 0.0,
        "negative_total_algorithms": len(summation.ALGORITHMS),
        "negative_relative_errors": negative_errors,
        "platform": bits.assert_ieee754_double(),
        "folding": {key: value for key, value in bits.folding_is_faithful().items()},
        "machine_epsilon": float.fromhex("0x1p-52"),
        "half_ulp_relative": float.fromhex("0x1p-53"),
    }


def run(profile: Profile = PUBLISHED) -> dict:
    """Everything, in one dictionary, ready to be serialised or fingerprinted."""
    if not isinstance(profile, Profile):
        raise TypeError(f"run() wants a Profile, got {type(profile).__name__}")
    return {
        "profile": profile.as_dict(),
        "seed": datasets.BASE_SEED,
        "self_checks": self_checks(profile),
        "growth": growth_sweep(profile),
        "condition": condition_sweep(profile),
        "cancellation": cancellation_facts(),
        "associativity": associativity_facts(profile),
    }


def headline(payload: dict) -> dict:
    """The handful of numbers the README and the page lead with, pulled from the payload.

    Extracted here rather than retyped in two places, so a README figure and a page figure cannot
    drift apart, and neither can drift from the run.
    """
    uniform = payload["growth"]["uniform"]["algorithms"]
    wide = payload["growth"]["cancelling_wide"]["algorithms"]
    condition = payload["condition"]["algorithms"]
    spreads = {row["dataset"]: row for row in payload["associativity"]["spreads"]}
    quadratic = payload["cancellation"]["quadratic"]
    collapsed = [row for row in quadratic if row["discriminant_collapsed"]]
    return {
        "sizes": payload["growth"]["uniform"]["sizes"],
        "naive_exponent_uniform": uniform["naive"]["fit"]["exponent"],
        "naive_r2_uniform": uniform["naive"]["fit"]["r_squared"],
        "naive_exponent_loguniform":
            payload["growth"]["loguniform"]["algorithms"]["naive"]["fit"]["exponent"],
        "naive_r2_loguniform":
            payload["growth"]["loguniform"]["algorithms"]["naive"]["fit"]["r_squared"],
        "neumaier_exponent_uniform": uniform["neumaier"]["fit"]["exponent"],
        "neumaier_r2_uniform": uniform["neumaier"]["fit"]["r_squared"],
        "kahan_exponent_uniform": uniform["kahan"]["fit"]["exponent"],
        "pairwise_exponent_uniform": uniform["pairwise"]["fit"]["exponent"],
        "naive_growth_ratio_uniform": uniform["naive"]["growth_ratio"],
        "naive_growth_ratio_loguniform":
            payload["growth"]["loguniform"]["algorithms"]["naive"]["growth_ratio"],
        "naive_condition_exponent": condition["naive"]["fit"]["exponent"],
        "neumaier_condition_exponent": condition["neumaier"]["fit"]["exponent"],
        "naive_max_ulps_wide": wide["naive"]["max_ulps"],
        "neumaier_max_ulps_wide": wide["neumaier"]["max_ulps"],
        "fsum_max_ulps_wide": wide["fsum"]["max_ulps"],
        "cancelling_representable":
            sum(payload["growth"]["cancelling"]["exact_representable"]),
        "cancelling_instances": payload["growth"]["cancelling"]["instances"],
        "cancelling_wide_representable":
            sum(payload["growth"]["cancelling_wide"]["exact_representable"]),
        "cancelling_wide_instances": payload["growth"]["cancelling_wide"]["instances"],
        "worst_spread_dataset": max(spreads.values(), key=lambda r: r["spread_ulps"])["dataset"],
        "worst_spread_ulps": max(row["spread_ulps"] for row in spreads.values()),
        "worst_spread_distinct": max(spreads.values(),
                                     key=lambda r: r["spread_ulps"])["distinct_results"],
        "worst_spread_orders": max(spreads.values(),
                                   key=lambda r: r["spread_ulps"])["orders"],
        "uniform_spread_ulps": spreads["uniform"]["spread_ulps"],
        "uniform_spread_distinct": spreads["uniform"]["distinct_results"],
        "first_collapse_k": collapsed[0]["k"] if collapsed else None,
        "collapse_b": payload["cancellation"]["collapse"]["b"],
        "worst_one_plus_x": min(row["correct_digits"]
                                for row in payload["cancellation"]["one_plus_x"]),
        "kahan_trap_kahan": payload["associativity"]["kahan_vs_neumaier"]["kahan"],
        "kahan_trap_neumaier": payload["associativity"]["kahan_vs_neumaier"]["neumaier"],
        "kahan_trap_exact": payload["associativity"]["kahan_vs_neumaier"]["exact"],
    }


def flatten(payload: dict, prefix: str = "") -> list[str]:
    """A stable, order independent line per leaf value, for hashing and for eyeballing a diff.

    Floats are formatted with `repr`, which round trips exactly, so a fingerprint moves on a
    change of one bit in the last place. Anything coarser would let a sabotage that shifts a
    result by an ulp pass gate 2 as a no-op.
    """
    lines = []
    if isinstance(payload, dict):
        for key in sorted(payload, key=str):
            lines += flatten(payload[key], f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(payload, (list, tuple)):
        for index, item in enumerate(payload):
            lines += flatten(item, f"{prefix}[{index}]")
    elif isinstance(payload, float):
        if math.isnan(payload):
            lines.append(f"{prefix}=nan")
        else:
            lines.append(f"{prefix}={payload!r}")
    else:
        lines.append(f"{prefix}={payload!r}")
    return lines
