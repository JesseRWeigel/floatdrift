"""Six ways to add a list of doubles, none of which agree.

Written as explicit loops rather than as calls to `sum()`, for two reasons. The first is that
`sum()` is naive summation and using it here would make the naive arm indistinguishable from a
builtin, which hides what is being measured. The second is that a reader should be able to see
the single line that each algorithm adds to the naive loop, because that line is the entire
subject of this project.

The compensated algorithms depend on the compiler NOT reassociating `(a + b) - a`. In C at
`-ffast-math` that expression is optimised to `b` and Kahan summation silently becomes naive
summation. CPython performs no such reassociation, and `tests/test_summation.py` asserts it by
running Kahan on an input where the compensation is the entire answer.
"""

from __future__ import annotations

from typing import Sequence

PAIRWISE_BLOCK = 8


def naive(values: Sequence[float]) -> float:
    """Left to right accumulation. One rounding per element, into a total that keeps growing.

    The error is not caused by the values being inexact. It is caused by the running total
    getting large while the increments stay small, so each increment is rounded relative to a
    number it is dwarfed by.
    """
    total = 0.0
    for value in values:
        total += value
    return total


def pairwise(values: Sequence[float], block: int = PAIRWISE_BLOCK) -> float:
    """Sum halves, then add the halves. The error bound goes from O(n) to O(log n).

    Nothing is compensated. The only change is that no partial sum ever accumulates more than
    log2(n) roundings before it is combined, because the additions form a balanced tree instead
    of a chain. It costs nothing per element, which is why it is what numpy does.

    Blocks smaller than `block` fall back to a naive loop, the same tradeoff numpy makes: below
    that size the recursion costs more than the accuracy it buys.
    """
    count = len(values)
    if count <= block:
        return naive(values)
    middle = count // 2
    return pairwise(values[:middle], block) + pairwise(values[middle:], block)


def kahan(values: Sequence[float]) -> float:
    """Kahan compensated summation. Carry the rounding of each step into the next.

    `(total + y) - total` recovers the part of `y` that the addition kept; subtracting that from
    `y` leaves the part it threw away, which is added back on the following iteration. The error
    stops depending on n at all, up to a term in n*eps**2 that is unmeasurable at these sizes.

    Its known weakness is in this file on purpose: when an incoming value is larger than the
    running total, the compensation is computed on the wrong side of the pair and the correction
    is lost. `neumaier` fixes exactly that, and the datasets in `datasets.py` include one that
    tells the two apart.
    """
    total = 0.0
    compensation = 0.0
    for value in values:
        adjusted = value - compensation
        candidate = total + adjusted
        compensation = (candidate - total) - adjusted
        total = candidate
    return total


def neumaier(values: Sequence[float]) -> float:
    """Kahan-Babuska-Neumaier. Kahan, with the branch that Kahan gets wrong.

    The difference is the comparison: whichever of the running total and the incoming value is
    larger is the one the lost low bits are measured against. The compensation is accumulated
    separately and added once at the end, rather than fed back each step.
    """
    total = 0.0
    compensation = 0.0
    for value in values:
        candidate = total + value
        if abs(total) >= abs(value):
            compensation += (total - candidate) + value
        else:
            compensation += (value - candidate) + total
        total = candidate
    return total + compensation


def ascending(values: Sequence[float]) -> float:
    """Naive summation over the values sorted by increasing magnitude.

    The folk advice. Whether it helps is measured rather than asserted; see the README.
    """
    return naive(sorted(values, key=abs))


def descending(values: Sequence[float]) -> float:
    """Naive summation over the values sorted by decreasing magnitude."""
    return naive(sorted(values, key=abs, reverse=True))


def fsum(values: Sequence[float]) -> float:
    """`math.fsum`, which is correctly rounded: the nearest double to the exact sum, always.

    Present as the ceiling. No algorithm returning a single double can beat it, and measuring it
    against the exact rational answer is how this project checks that its own ground truth is
    right rather than merely self consistent.
    """
    import math

    return math.fsum(values)


ALGORITHMS = {
    "naive": naive,
    "ascending": ascending,
    "descending": descending,
    "pairwise": pairwise,
    "kahan": kahan,
    "neumaier": neumaier,
    "fsum": fsum,
}

#: The arms that get a fitted growth exponent. `fsum` is excluded because it is bit exact often
#: enough that the fit would be taking log10 of zero; it is measured in ulps instead, where its
#: guarantee is a number rather than a limit.
FITTED = ("naive", "ascending", "descending", "pairwise", "kahan", "neumaier")
