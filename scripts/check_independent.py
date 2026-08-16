#!/usr/bin/env python3
"""Recompute the published headline numbers with code that imports nothing from floatdrift.

The trap: a check that compares the published page against the script that generated it cannot
catch a bug in that script. Both sides come from the same aggregator, so they agree while being
wrong together. An agent in this fleet made an aggregator undercount on purpose and only an
independent recount noticed.

So this file is a second reader. It regenerates the inputs from the published seed, sums them
with its own algorithms written from scratch, computes the exact reference in `decimal` at 200
digits rather than in `fractions`, fits the exponent with its own least squares, and requires the
result to match `docs/measured.json` within a stated tolerance. If floatdrift's exact path, its
Kahan loop or its fitter were wrong, this would disagree.

Where it deliberately does not differ: the seed derivation. `random.Random(seed_string)` is the
input to the whole measurement, so reproducing it is the point rather than a shortcut. It is
written out here in full instead of imported, and if floatdrift changes how it derives a seed
this file goes red.

Its own independence is checked rather than asserted. `is_independent` reads a file and rejects
it for importing the package, for computing an import name at run time, or for a relative
import; the probes in scripts/probes/ are four files it must accept or reject as labelled, so a
check that had stopped working could not report a clean bill on itself.
"""

from __future__ import annotations

import decimal
import json
import math
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "docs", "measured.json")
PROBES = os.path.join(ROOT, "scripts", "probes")

#: Enough digits that the reference is never the limiting factor. A double carries about 17.
WORKING_DIGITS = 200


# --------------------------------------------------------------------------- independence audit

FORBIDDEN_IMPORT = re.compile(r"^\s*(?:from|import)\s+floatdrift\b", re.M)
RELATIVE_IMPORT = re.compile(r"^\s*from\s+\.", re.M)
COMPUTED_IMPORT = re.compile(r"__import__\s*\(|importlib\.import_module\s*\(")


def is_independent(path: str) -> tuple[bool, str]:
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    if FORBIDDEN_IMPORT.search(text):
        return False, "imports floatdrift"
    if RELATIVE_IMPORT.search(text):
        return False, "uses a relative import, so it is inside the package"
    if COMPUTED_IMPORT.search(text):
        return False, "builds an import name at run time, which the two checks above cannot see"
    return True, "imports nothing from floatdrift, no computed and no relative import"


# --------------------------------------------------------------------------- inputs, from seed

BASE_SEED = "floatdrift-2026-08-15"


def uniform(n: int, trial: int) -> list:
    rng = random.Random(f"{BASE_SEED}|uniform|{n}|{trial}")
    return [rng.random() for _ in range(n)]


def loguniform(n: int, trial: int) -> list:
    rng = random.Random(f"{BASE_SEED}|loguniform|{n}|{trial}")
    return [rng.random() * (10.0 ** rng.uniform(-8, 8)) for _ in range(n)]


def cancelling_wide(n: int, trial: int, target: float = 1e-6) -> list:
    rng = random.Random(f"{BASE_SEED}|cancelling_wide|{n}|{trial}")
    head = [rng.uniform(-1.0, 1.0) * (10.0 ** rng.uniform(-14, 2)) for _ in range(n - 1)]
    return head + [target - math.fsum(head)]


GENERATORS = {"uniform": uniform, "loguniform": loguniform, "cancelling_wide": cancelling_wide}


# --------------------------------------------------------------------------- its own arithmetic

def exact_total(values) -> decimal.Decimal:
    """The exact sum, in decimal rather than in fractions.

    A double is a dyadic rational and 10 is divisible by 2, so its decimal expansion terminates
    and `Decimal(float)` is exact. At 200 digits of working precision no addition here rounds,
    for values in the ranges these datasets produce, and `assert_no_rounding` below checks that
    claim instead of asserting it.
    """
    with decimal.localcontext() as context:
        context.prec = WORKING_DIGITS
        context.traps[decimal.Inexact] = True
        total = decimal.Decimal(0)
        for value in values:
            total += decimal.Decimal(value)
        return +total


def own_naive(values) -> float:
    total = 0.0
    for value in values:
        total = total + value
    return total


def own_kahan_neumaier(values) -> float:
    """Written from the description of the algorithm, not copied from the package."""
    running = 0.0
    correction = 0.0
    for value in values:
        provisional = running + value
        if abs(running) < abs(value):
            correction = correction + ((value - provisional) + running)
        else:
            correction = correction + ((running - provisional) + value)
        running = provisional
    return running + correction


def relative_error(approx: float, reference: decimal.Decimal) -> float:
    with decimal.localcontext() as context:
        context.prec = WORKING_DIGITS
        return float(abs(decimal.Decimal(approx) - reference) / abs(reference))


def own_fit(sizes, errors) -> float:
    """Least squares on log10(error) against log10(n), written out longhand."""
    points = [(math.log10(n), math.log10(e)) for n, e in zip(sizes, errors) if e > 0]
    count = len(points)
    mean_x = sum(x for x, _ in points) / count
    mean_y = sum(y for _, y in points) / count
    top = sum((x - mean_x) * (y - mean_y) for x, y in points)
    bottom = sum((x - mean_x) ** 2 for x, _ in points)
    return top / bottom


def own_rms(values) -> float:
    return math.sqrt(sum(v * v for v in values) / len(values))


# --------------------------------------------------------------------------- the check itself

def close(got: float, want: float, tolerance: float, label: str, problems: list) -> None:
    if want == 0:
        agreed = got == 0
        gap = abs(got)
    else:
        gap = abs(got - want) / abs(want)
        agreed = gap <= tolerance
    if not agreed:
        problems.append(f"{label}: recomputed {got!r}, published {want!r}, "
                        f"relative gap {gap:.3e} over the {tolerance:.0e} tolerance")


def main() -> int:
    problems: list[str] = []

    # --- does this file still qualify as independent, and does the audit still work
    ok, reason = is_independent(os.path.abspath(__file__))
    if not ok:
        print(f"FAIL this checker is not independent: {reason}")
        return 1
    print(f"  independent: {reason}")

    expected = {"probe_clean.py": True, "probe_imports.py": False, "probe_computed.py": False,
                "probe_relative.py": False}
    for name, should_pass in sorted(expected.items()):
        path = os.path.join(PROBES, name)
        if not os.path.exists(path):
            problems.append(f"the probe {name} is missing, so the audit was never exercised")
            continue
        verdict, why = is_independent(path)
        if verdict != should_pass:
            problems.append(f"probe {name}: expected {'accept' if should_pass else 'reject'}, "
                            f"got {'accept' if verdict else 'reject'} ({why})")
        else:
            print(f"  {'accepted' if should_pass else 'rejected'} as required: {name}")

    if not os.path.exists(DATA):
        print(f"FAIL {os.path.relpath(DATA, ROOT)} is missing. Run "
              f"`python3 scripts/build_docs.py --measure` to produce it.")
        return 1
    with open(DATA, encoding="utf-8") as handle:
        published = json.load(handle)

    if published["seed"] != BASE_SEED:
        print(f"FAIL the published seed is {published['seed']!r} and this checker knows "
              f"{BASE_SEED!r}. The inputs it regenerates are not the inputs that were measured.")
        return 1
    print(f"  seed agrees: {BASE_SEED}")

    # --- the growth curves, recomputed from the seed
    for dataset in ("uniform", "loguniform"):
        block = published["growth"][dataset]
        sizes = block["sizes"]
        trials = block["trials"]
        recomputed = {"naive": [], "neumaier": []}
        for n in sizes:
            per_trial = {"naive": [], "neumaier": []}
            for trial in range(trials):
                values = GENERATORS[dataset](n, trial)
                reference = exact_total(values)
                per_trial["naive"].append(relative_error(own_naive(values), reference))
                per_trial["neumaier"].append(
                    relative_error(own_kahan_neumaier(values), reference))
            for name in recomputed:
                recomputed[name].append(own_rms(per_trial[name]))
        for name in recomputed:
            close(recomputed[name][-1],
                  block["algorithms"][name]["relative"][-1], 1e-12,
                  f"{dataset}/{name} error at n={sizes[-1]}", problems)
            close(own_fit(sizes, recomputed[name]),
                  block["algorithms"][name]["fit"]["exponent"], 1e-9,
                  f"{dataset}/{name} fitted exponent", problems)
        print(f"  {dataset} agrees: naive exponent "
              f"{own_fit(sizes, recomputed['naive']):+.4f}, "
              f"neumaier {own_fit(sizes, recomputed['neumaier']):+.4f}")

    # --- the claim that Neumaier lands on the correctly rounded answer on hard data
    block = published["growth"]["cancelling_wide"]
    n = block["sizes"][len(block["sizes"]) // 2]
    values = cancelling_wide(n, 0)
    reference = exact_total(values)
    with decimal.localcontext() as context:
        context.prec = WORKING_DIGITS
        nearest = float(reference)
        gap = decimal.Decimal(math.ulp(nearest))
        neumaier_ulps = float(abs(decimal.Decimal(own_kahan_neumaier(values)) - reference) / gap)
        naive_ulps = float(abs(decimal.Decimal(own_naive(values)) - reference) / gap)
    if neumaier_ulps > 0.5:
        problems.append(f"cancelling_wide n={n}: recomputed neumaier is {neumaier_ulps:.3f} ulp "
                        f"from the exact answer, so it is not correctly rounded after all")
    if naive_ulps < 1e4:
        problems.append(f"cancelling_wide n={n}: recomputed naive is only {naive_ulps:.3g} ulp "
                        f"out, so the published contrast is overstated")
    print(f"  cancelling_wide n={n} agrees: neumaier {neumaier_ulps:.3f} ulp, "
          f"naive {naive_ulps:.3g} ulp")

    # --- the representability claim, which is why the two cancelling datasets differ
    representable = 0
    for trial in range(block["trials"]):
        values = cancelling_wide(n, trial)
        total = exact_total(values)
        with decimal.localcontext() as context:
            context.prec = WORKING_DIGITS
            representable += decimal.Decimal(float(total)) == total
    if representable != 0:
        problems.append(f"cancelling_wide at n={n}: {representable} of {block['trials']} exact "
                        f"totals are representable, and the page says none are")
    print(f"  representability agrees: 0 of {block['trials']} wide totals are exact doubles")

    # --- the order dependence headline
    spread = next(row for row in published["associativity"]["spreads"]
                  if row["dataset"] == "cancelling_wide")
    base = cancelling_wide(spread["n"], 0)
    rng = random.Random(f"{BASE_SEED}|permute|cancelling_wide-naive|{spread['n']}|"
                        f"{spread['orders']}")
    seen = set()
    for _ in range(spread["orders"]):
        shuffled = list(base)
        rng.shuffle(shuffled)
        seen.add(own_naive(shuffled))
    if len(seen) != spread["distinct_results"]:
        problems.append(f"permutation spread: recomputed {len(seen)} distinct sums, "
                        f"the page says {spread['distinct_results']}")
    print(f"  order dependence agrees: {len(seen)} distinct doubles from "
          f"{spread['orders']} orderings")

    # --- did the decimal path round anywhere, which would make it a second approximation
    try:
        exact_total(loguniform(64, 0))
        exact_total(cancelling_wide(64, 0))
        print(f"  no rounding: {WORKING_DIGITS} digits held every exact sum with Inexact trapped")
    except decimal.Inexact:
        problems.append(f"the decimal reference rounded at {WORKING_DIGITS} digits, so it is a "
                        f"second approximation and not an independent exact answer")

    for message in problems:
        print(f"  FAIL {message}")
    if problems:
        print("INDEPENDENT CHECK FAILED")
        return 1
    print("INDEPENDENT CHECK PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
