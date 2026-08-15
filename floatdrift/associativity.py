"""The same numbers, added in a different order, giving a different answer.

Float addition is commutative and it is not associative. `(a + b) + c` and `a + (b + c)` are
different computations, and the difference is not a rounding artefact at the last digit; the
three element case below turns 1.0 into 0.0.

This is the cleanest of the three demonstrations in this project because it needs no reference at
all. Two runs over the identical multiset disagreeing with each other is a proof on its own, and
the exact sum only comes in afterwards, to say which of them is closer.

The practical form of it: a total computed by one thread ordering and by another will not match,
and no amount of care about the arithmetic fixes that, because the arithmetic is not the problem.
"""

from __future__ import annotations

import itertools
from fractions import Fraction

from . import bits, datasets, exact, summation


def three_element_case(values=(1e16, 1.0, -1e16)) -> dict:
    """All orderings of a three element multiset, and every distinct sum they produce.

    Six permutations of three values. The exact total is 1, and left to right accumulation
    returns 1.0 for some orderings and 0.0 for others, because 1e16 + 1 rounds back to 1e16:
    the gap between adjacent doubles up there is 2, so a 1 cannot be represented at all.
    """
    reference = exact.exact_sum(values)
    seen: dict[float, list[tuple[float, ...]]] = {}
    for order in itertools.permutations(values):
        total = summation.naive(order)
        seen.setdefault(total, []).append(order)
    return {
        "values": list(values),
        "exact": str(reference),
        "exact_float": float(reference),
        "distinct_sums": sorted(seen),
        "orderings": len(list(itertools.permutations(values))),
        "by_sum": {repr(total): [list(o) for o in orders] for total, orders in
                   sorted(seen.items())},
        "spacing_at_1e16": _spacing(values[0]),
        "worst_absolute_error": float(max(abs(Fraction(t) - reference) for t in seen)),
    }


def _spacing(value: float) -> float:
    import math

    return math.ulp(value)


def permutation_spread(dataset: str, n: int, orders: int, algorithm: str = "naive") -> dict:
    """Shuffle one multiset `orders` ways and count the distinct doubles that come back.

    Everything about the input is held fixed except the order of the additions, so every distinct
    result is caused by the order and by nothing else. Reported with the spread in ulps, which is
    the number that says how reproducible a total is: a pipeline that adds the same records in a
    different order gets an answer somewhere inside this band and has no way to tell which one.
    """
    base = datasets.generate(dataset, n, 0)
    reference = exact.exact_sum(base)
    if reference == 0:
        raise ValueError(f"{dataset} at n={n} sums to exactly zero, so relative spread is "
                         f"undefined; pick a dataset whose total is nonzero")
    summer = summation.ALGORITHMS[algorithm]

    results: dict[float, int] = {}
    for order in datasets.permutations_of(base, orders, f"{dataset}-{algorithm}"):
        total = summer(order)
        results[total] = results.get(total, 0) + 1

    distinct = sorted(results)
    lowest, highest = distinct[0], distinct[-1]
    nearest = exact.to_nearest_double(reference)
    errors = {total: exact.ulp_error(total, reference) for total in distinct}
    best = min(errors, key=lambda t: errors[t])
    worst = max(errors, key=lambda t: errors[t])
    return {
        "dataset": dataset,
        "algorithm": algorithm,
        "n": n,
        "orders": orders,
        "distinct_results": len(distinct),
        "most_common_count": max(results.values()),
        "lowest": lowest,
        "highest": highest,
        "spread_ulps": bits.ulp_distance(lowest, highest),
        "spread_relative": float((Fraction(highest) - Fraction(lowest)) / abs(reference)),
        "correctly_rounded_answer": nearest,
        "any_order_was_correct": nearest in results,
        "best_ulp_error": errors[best],
        "worst_ulp_error": errors[worst],
        # The reference is exact, so "the best ordering" is a fact about the data rather than a
        # comparison between two guesses.
        "best_result": best,
        "worst_result": worst,
    }


def ordering_rules(dataset: str, n: int, trials: int) -> dict:
    """Does adding smallest first actually help. Measured on each dataset instead of assumed.

    The folk rule is to sort by increasing magnitude before summing. It is a real effect with a
    real reason, and it is not universal, so the answer here is a per dataset ratio rather than a
    yes. A ratio below 1 means ascending order beat plain left to right order on this data.
    """
    ascending_errors, descending_errors, plain_errors = [], [], []
    for trial in range(trials):
        values = datasets.generate(dataset, n, trial)
        reference = exact.exact_sum(values)
        ascending_errors.append(exact.ulp_error(summation.ascending(values), reference))
        descending_errors.append(exact.ulp_error(summation.descending(values), reference))
        plain_errors.append(exact.ulp_error(summation.naive(values), reference))
    from .growth import rms

    plain = rms(plain_errors)
    return {
        "dataset": dataset,
        "n": n,
        "trials": trials,
        "plain_ulps": plain,
        "ascending_ulps": rms(ascending_errors),
        "descending_ulps": rms(descending_errors),
        "ascending_over_plain": (rms(ascending_errors) / plain) if plain else None,
        "descending_over_plain": (rms(descending_errors) / plain) if plain else None,
    }


def kahan_versus_neumaier() -> dict:
    """The fixed sequence where the two compensated algorithms disagree.

    Reported because "Kahan summation" is used as a single idea, and the two most common versions
    of it are not the same algorithm. On this input Kahan's compensation is computed against a
    running total smaller than the value arriving, which is the one case its subtraction cannot
    recover, and the correction is rounded away.
    """
    values = datasets.kahan_trap()
    reference = exact.exact_sum(values)
    out = {"values": list(values), "exact": float(reference)}
    for name in ("naive", "kahan", "neumaier", "fsum"):
        total = summation.ALGORITHMS[name](values)
        out[name] = total
        out[f"{name}_correct"] = Fraction(total) == reference
    return out
