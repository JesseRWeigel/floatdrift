"""Seeded inputs. Every number this project publishes can be regenerated from the seed below.

`random.Random` seeded with a string runs that string through SHA-512 before initialising the
Mersenne Twister, which is specified behaviour and does not depend on the platform's hash
randomisation, the word size, or the C library. So a seed string produces the same sequence of
doubles on any CPython 3, and the fingerprints in this repository are reproducible rather than
merely repeatable on one machine.

Each dataset isolates one thing.

  uniform      condition number 1. Whatever error appears is caused by n and nothing else.
  loguniform   the same sum spread over sixteen orders of magnitude, so small terms fall off the
               bottom of a large running total. Still all positive, so still perfectly conditioned.
  cancelling   mixed signs arranged so the exact total is tiny. The condition number is the
               subject, and it is measured per instance rather than assumed.
  harmonic     1/k. No randomness at all, and the classic worked example.
  alternating  (-1)**(k+1)/k, which converges to ln 2 slowly and cancels at every step.
  kahan_trap   a short sequence built to make Kahan and Neumaier disagree, so the two are not
               reported as interchangeable on the strength of them agreeing everywhere else.
"""

from __future__ import annotations

import random
from typing import Sequence

#: Written into every output. Changing it changes every measured number in this repository,
#: which is the point of it being a single named constant rather than a literal in six places.
BASE_SEED = "floatdrift-2026-08-15"


def rng_for(name: str, n: int, trial: int) -> random.Random:
    """One independent stream per (dataset, size, trial), all derived from `BASE_SEED`.

    Deriving per cell rather than drawing from one long stream means the values used at n=1024
    do not depend on how many sizes were measured before it, so adding a size to the sweep does
    not silently change every other point.
    """
    return random.Random(f"{BASE_SEED}|{name}|{n}|{trial}")


def uniform(n: int, trial: int = 0) -> tuple[float, ...]:
    """n draws from [0, 1). All positive, so the condition number is exactly 1."""
    rng = rng_for("uniform", n, trial)
    return tuple(rng.random() for _ in range(n))


def loguniform(n: int, trial: int = 0) -> tuple[float, ...]:
    """n positive values spanning 1e-8 to 1e8. Perfectly conditioned and still hard to add."""
    rng = rng_for("loguniform", n, trial)
    return tuple(rng.random() * (10.0 ** rng.uniform(-8, 8)) for _ in range(n))


def cancelling(n: int, trial: int = 0, target: float = 1e-6) -> tuple[float, ...]:
    """Mixed signs whose exact total is near `target`, so the condition number is large.

    Built by drawing n-1 values in [-1, 1) and choosing the last so the total lands near the
    target. The last element is computed with `math.fsum` and then rounded into a double, so the
    exact total is close to but not equal to `target`. That is deliberate: an exact total of a
    round decimal would be a value no float algorithm has to work for.
    """
    import math

    rng = rng_for("cancelling", n, trial)
    head = [rng.uniform(-1.0, 1.0) for _ in range(n - 1)]
    tail = target - math.fsum(head)
    return tuple(head + [tail])


def cancelling_wide(n: int, trial: int = 0, target: float = 1e-6) -> tuple[float, ...]:
    """`cancelling`, with the terms spread over sixteen orders of magnitude.

    This dataset exists because the plain `cancelling` one is too clean, and the project only
    found that out by measuring it. Every value `random.uniform(-1, 1)` returns is an integer
    multiple of 2**-52, so their exact total is an integer multiple of 2**-52 as well, and once
    cancellation has pulled that total down to 1e-6 it needs only about thirty significant bits.
    It is therefore exactly representable as a double, and a correctly rounded algorithm scores
    an error of precisely zero on it. That is a true measurement of a rigged question.

    Spreading the magnitudes puts the finest term far below the last place of the answer, so the
    exact total needs more bits than a double has and no algorithm can be exactly right. The
    `exact_representable` field in the output reports which of the two a dataset is, measured per
    instance, so the difference is visible on the page instead of being a footnote here.
    """
    import math

    rng = rng_for("cancelling_wide", n, trial)
    head = [rng.uniform(-1.0, 1.0) * (10.0 ** rng.uniform(-14, 2)) for _ in range(n - 1)]
    return tuple(head + [target - math.fsum(head)])


def harmonic(n: int, trial: int = 0) -> tuple[float, ...]:
    """1/1, 1/2, ... 1/n. No seed involved; `trial` is accepted and ignored for uniformity."""
    return tuple(1.0 / k for k in range(1, n + 1))


def alternating(n: int, trial: int = 0) -> tuple[float, ...]:
    """1 - 1/2 + 1/3 - ... The partial sums approach ln 2 and every step cancels."""
    return tuple((1.0 if k % 2 else -1.0) / k for k in range(1, n + 1))


def kahan_trap(n: int = 0, trial: int = 0) -> tuple[float, ...]:
    """A sequence where the incoming value dwarfs the running total, which is Kahan's blind spot.

    Kahan measures the lost low bits of `value` against `total`. When `value` is the larger of
    the two that comparison is the wrong way round and the correction is itself rounded away.
    Neumaier branches on the magnitudes and keeps it. Both arguments are ignored; the sequence is
    fixed, because a sequence that only sometimes triggers the case would make the difference
    between the two algorithms look like noise.
    """
    return (1.0, 1e100, 1.0, -1e100)


#: name -> (generator, is seeded, one-line description used on the published page)
#:
#: `is_seeded` is false for the two deterministic series. They produce one sequence per size, so
#: running them for many trials would average identical numbers and report a spurious spread of
#: zero. The pipeline runs those at a single trial and says so.
DATASETS = {
    "uniform": (uniform, True, "n draws from [0,1), condition number 1"),
    "loguniform": (loguniform, True, "positive, spanning 1e-8 to 1e8"),
    "cancelling": (cancelling, True, "mixed signs on one scale, exact total near 1e-6"),
    "cancelling_wide": (cancelling_wide, True, "mixed signs over 1e-14 to 1e2, total near 1e-6"),
    "harmonic": (harmonic, False, "1/k for k in 1..n"),
    "alternating": (alternating, False, "(-1)^(k+1)/k, converging on ln 2"),
}


def generate(name: str, n: int, trial: int = 0) -> tuple[float, ...]:
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(DATASETS)}")
    return DATASETS[name][0](n, trial)


def permutations_of(values: Sequence[float], count: int, label: str) -> list[tuple[float, ...]]:
    """`count` distinct shuffles of the same multiset, from a seed derived from `label`.

    The multiset is identical in every one of them. Anything that differs between the sums is
    caused by the order of the additions and by nothing else, which is the whole demonstration.
    """
    rng = random.Random(f"{BASE_SEED}|permute|{label}|{len(values)}|{count}")
    out = []
    for _ in range(count):
        shuffled = list(values)
        rng.shuffle(shuffled)
        out.append(tuple(shuffled))
    return out
