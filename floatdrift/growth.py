"""Fit the growth of error against n, so "grows linearly" is a measured number with a residual.

"Naive summation's error grows with n and Kahan's does not" is the standard sentence, and as
written it is not checkable. This module turns it into an exponent. Take the RMS relative error
at each size, fit

    log10(error) = intercept + exponent * log10(n)

by ordinary least squares, and report the exponent together with R-squared and the largest
residual, so a fit that does not describe the data cannot be read as if it did.

That last part matters for the compensated arms. Kahan's error really is flat, so the fit has
almost no signal to work with and R-squared collapses toward zero. A low R-squared on a flat
line is the correct answer and not a failed measurement, which is why the exponent is never
reported without it.
"""

from __future__ import annotations

import math
from typing import Sequence


class Fit:
    """The result of one least squares fit, carrying enough to tell a good fit from a bad one."""

    __slots__ = ("exponent", "intercept", "r_squared", "max_residual", "points", "skipped_zero")

    def __init__(self, exponent: float, intercept: float, r_squared: float,
                 max_residual: float, points: int, skipped_zero: int):
        self.exponent = exponent
        self.intercept = intercept
        self.r_squared = r_squared
        self.max_residual = max_residual
        self.points = points
        self.skipped_zero = skipped_zero

    def predict(self, n: float) -> float:
        return 10.0 ** (self.intercept + self.exponent * math.log10(n))

    def as_dict(self) -> dict:
        return {
            "exponent": self.exponent,
            "intercept": self.intercept,
            "r_squared": self.r_squared,
            "max_residual": self.max_residual,
            "points": self.points,
            "skipped_zero": self.skipped_zero,
        }


def rms(values: Sequence[float]) -> float:
    """Root mean square, used to combine trials at one size.

    RMS rather than the mean because rounding errors are signed and roughly symmetric, so the
    quantity with a clean theoretical growth law is the second moment. The mean of |error| would
    also work and differs by a constant factor, which the intercept absorbs and the exponent,
    the thing being reported, does not see at all.
    """
    if not values:
        raise ValueError("rms of an empty sequence")
    total = 0.0
    for value in values:
        total += value * value
    return math.sqrt(total / len(values))


def fit_power_law(sizes: Sequence[int], errors: Sequence[float]) -> Fit:
    """Least squares on log10(error) against log10(n).

    Sizes whose error is exactly zero are dropped and counted, because log10(0) has no value and
    silently substituting a floor would invent an exponent out of the floor's position.
    """
    if len(sizes) != len(errors):
        raise ValueError(f"{len(sizes)} sizes against {len(errors)} errors")
    xs, ys, skipped = [], [], 0
    for size, error in zip(sizes, errors):
        if error <= 0.0:
            skipped += 1
            continue
        if not math.isfinite(error):
            raise ValueError(f"cannot fit a non-finite error at n={size}: {error!r}")
        xs.append(math.log10(size))
        ys.append(math.log10(error))
    if len(xs) < 3:
        raise ValueError(
            f"a power law fit needs at least 3 sizes with a nonzero error, got {len(xs)} "
            f"({skipped} of {len(sizes)} sizes were exactly right). Widen the size sweep or "
            f"raise the trial count so the RMS is not zero.")

    count = len(xs)
    mean_x = sum(xs) / count
    mean_y = sum(ys) / count
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    variance = sum((x - mean_x) ** 2 for x in xs)
    if variance == 0.0:
        raise ValueError("every size in the sweep is the same, so there is nothing to fit")
    exponent = covariance / variance
    intercept = mean_y - exponent * mean_x

    residuals = [y - (intercept + exponent * x) for x, y in zip(xs, ys)]
    residual_sum = sum(r * r for r in residuals)
    total_sum = sum((y - mean_y) ** 2 for y in ys)
    r_squared = 1.0 - residual_sum / total_sum if total_sum > 0 else 0.0
    return Fit(exponent, intercept, r_squared, max(abs(r) for r in residuals), count, skipped)


def growth_ratio(errors: Sequence[float]) -> float:
    """last / first. The fit's claim, stated in a way that needs no model at all.

    A fitted exponent is a model and a model can be wrong. The ratio of the error at the largest
    size to the error at the smallest is a direct observation, and if the two disagree about the
    story then the fit is the one to distrust.
    """
    if len(errors) < 2:
        raise ValueError("a growth ratio needs at least two sizes")
    if errors[0] == 0.0:
        return math.inf if errors[-1] > 0 else 1.0
    return errors[-1] / errors[0]
