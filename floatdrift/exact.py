"""The ground truth every error in this project is measured against.

The mistake this module exists to avoid: comparing one float algorithm to another and calling the
difference "error". The difference between two approximations bounds nothing. It can be small
while both are wrong, and it attributes the whole gap to whichever one you decided was the
reference.

A Python float is a rational number, exactly. `Fraction(x)` is not a conversion, it is the same
value written differently, so `sum(Fraction(v) for v in values)` is the exact sum of the inputs
with no rounding anywhere. Every error reported downstream is the distance from that.

`math.fsum` is used only as a cross-check. It is correctly rounded, so it must always land on the
nearest double to the exact sum, and a run where it does not means the exact path is broken.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Iterable, Sequence

from . import bits


def exact_sum(values: Iterable[float]) -> Fraction:
    """The exact sum of a sequence of doubles. No rounding occurs at any point.

    Done on integers rather than by adding Fractions. Every double is an integer over a power of
    two, so putting them all over the largest denominator turns the sum into one integer
    accumulation with no gcd on each step. The result is identical to `sum(Fraction(v) ...)`, and
    `slow_exact_sum` below is that literal version, asserted equal to this one in the tests. It
    is a speed change and not an accuracy one: the sweep runs to n = 2**18 across six algorithms
    and the Fraction loop is roughly two orders of magnitude too slow for that.
    """
    numerators = []
    denominator = 1
    for value in values:
        numerator, den = float(value).as_integer_ratio()
        numerators.append((numerator, den))
        if den > denominator:
            denominator = den
    total = 0
    for numerator, den in numerators:
        total += numerator * (denominator // den)
    return Fraction(total, denominator)


def slow_exact_sum(values: Iterable[float]) -> Fraction:
    """The obvious version, kept as the check on the fast one. Used by the tests, not the sweep."""
    total = Fraction(0)
    for value in values:
        total += Fraction(value)
    return total


def absolute_error(approx: float, reference: Fraction) -> Fraction:
    """|approx - reference| as an exact rational. Never a float subtraction."""
    if math.isnan(approx) or math.isinf(approx):
        raise ValueError(f"cannot measure the error of a non-finite result: {approx!r}")
    return abs(Fraction(approx) - reference)


def relative_error(approx: float, reference: Fraction) -> float:
    """|approx - reference| / |reference|, as a float for plotting.

    Returned as a float only at the very last step. The subtraction and the division both happen
    in exact rational arithmetic, so a relative error of 1e-17 is a real 1e-17 and not the
    residue of two roundings that happened to differ.
    """
    if reference == 0:
        raise ValueError("relative error against a zero reference is undefined; "
                         "use absolute_error or ulp_error for a cancelling dataset")
    return float(absolute_error(approx, reference) / abs(reference))


def ulp_error(approx: float, reference: Fraction) -> float:
    """The error in units in the last place of the correctly rounded answer.

    This is the unit that makes "as good as a double can be" a number rather than an opinion:
    correctly rounded means at most 0.5, and nothing can do better than 0.
    """
    nearest = to_nearest_double(reference)
    step = math.ulp(nearest) if nearest != 0 else math.ulp(0.0)
    return float(absolute_error(approx, reference) / Fraction(step))


def to_nearest_double(reference: Fraction) -> float:
    """The double closest to an exact rational, rounding half to even, as IEEE 754 requires.

    `float(Fraction)` in CPython already rounds correctly, and this wrapper exists so that the
    property is asserted somewhere rather than assumed. The assertion is in tests/test_exact.py
    against `math.fsum`, which is independently correctly rounded.
    """
    return float(reference)


def condition_number(values: Sequence[float]) -> float:
    """sum |x_i| / |sum x_i|, computed exactly, then converted once.

    This is the number that decides how much error summation is allowed to have. A well
    conditioned sum, every term the same sign, has a condition number of 1 and no algorithm can
    blame the data. A condition number of 1e12 means the exact answer is twelve orders of
    magnitude smaller than the terms that built it, and even a perfect algorithm working in
    doubles can only be asked for so much.
    """
    total = exact_sum(values)
    if total == 0:
        return math.inf
    magnitude = Fraction(0)
    for value in values:
        magnitude += abs(Fraction(value))
    return float(magnitude / abs(total))


def check_fsum_agrees(values: Sequence[float]) -> tuple[bool, float, float]:
    """`math.fsum` must equal the correctly rounded exact sum. Returns (agreed, fsum, rounded).

    A disagreement means the exact path in this module is wrong, since fsum's correct rounding is
    a documented guarantee of the standard library. Used as a self check, not as the reference.
    """
    reference = exact_sum(values)
    rounded = to_nearest_double(reference)
    got = math.fsum(values)
    return bits.bits(got) == bits.bits(rounded), got, rounded
