"""Subtracting two nearly equal doubles, and counting the digits that go missing.

Accumulation is a slow leak. Cancellation is the whole tank at once: one subtraction can take a
result from sixteen correct digits to zero, and the answer that comes back is not flagged in any
way. It is a normal double with a normal bit pattern, and every digit it prints is a digit the
machine invented on the way out.

Nothing here is asserted from theory. Each measurement carries the bit pattern of the result it
is about, so the count of digits lost can be read off the trailing zeros independently of the
arithmetic that produced the count.

The reference for the quadratic sweep is `decimal.Decimal` at 60 significant digits, not another
double. Comparing two doubles cannot show a double being wrong.
"""

from __future__ import annotations

import decimal
import math
from fractions import Fraction

from . import bits

#: Working precision for the quadratic reference. The measurements it grades run to about 17
#: significant digits, so 60 leaves the reference three times the precision of the thing it is
#: judging and the comparison is not limited by the reference.
REFERENCE_DIGITS = 60


def one_plus_x_minus_one(exponents=range(1, 18)) -> list[dict]:
    """`(1 + x) - 1` for x = 10**-k. The true answer is x, and the machine's answer is not.

    Every operand is read out of a list built at run time. That is not decoration. CPython's
    peephole optimiser folds `(1.0 + 1e-10) - 1.0` at compile time, and a demonstration written
    that way would be reporting the compiler's arithmetic rather than the program's. It happens
    that CPython folds in the same binary64 it runs in, which `bits.folding_is_faithful` measures
    rather than assumes, but the loop below does not depend on that being true.
    """
    rows = []
    one = [1.0][0]
    for k in exponents:
        x = float(f"1e-{k}")
        computed = (one + x) - one
        truth = Fraction(10) ** -k
        rows.append({
            "k": k,
            "x": x,
            "x_bits": bits.bit_string(x),
            "computed": computed,
            "computed_bits": bits.bit_string(computed),
            "trailing_zero_bits": bits.trailing_zero_bits(computed),
            # x is itself only the nearest double to 10**-k, so the digits are counted against
            # the decimal the reader typed, not against the double it turned into. Counting
            # against the double would credit the operation with the input's own rounding.
            "correct_digits": bits.significant_decimal_digits(computed, truth),
            "ulps_from_x": bits.ulp_distance(computed, x),
        })
    return rows


def _high_precision_roots(a: float, b: float, c: float) -> tuple[Fraction, Fraction]:
    """The true roots of a x**2 + b x + c, to `REFERENCE_DIGITS`, returned as exact rationals.

    `Decimal(float)` is exact, so the coefficients enter with no error. Only the square root is
    approximate, and it is approximate at 60 digits.
    """
    with decimal.localcontext() as context:
        context.prec = REFERENCE_DIGITS
        da, db, dc = decimal.Decimal(a), decimal.Decimal(b), decimal.Decimal(c)
        disc = db * db - 4 * da * dc
        if disc < 0:
            raise ValueError(f"complex roots for a={a} b={b} c={c}; this sweep wants real ones")
        root = disc.sqrt()
        larger = (-db - root) / (2 * da) if db > 0 else (-db + root) / (2 * da)
        smaller = dc / (da * larger)
    return Fraction(smaller), Fraction(larger)


def naive_small_root(a: float, b: float, c: float) -> float:
    """The formula out of the textbook. For b > 0 the numerator cancels catastrophically."""
    return (-b + math.sqrt(b * b - 4.0 * a * c)) / (2.0 * a)


def stable_small_root(a: float, b: float, c: float) -> float:
    """The same root without the subtraction. Add the like signs, then divide.

    q gets the two terms of the same sign so nothing cancels, and the small root comes out of
    c / q instead of out of a difference. It is the same algebra; the roots satisfy x1*x2 = c/a.
    """
    root = math.sqrt(b * b - 4.0 * a * c)
    q = -0.5 * (b + math.copysign(root, b))
    return c / q


def quadratic_sweep(exponents=range(1, 13), a: float = 1.0, c: float = 1.0) -> list[dict]:
    """x**2 + b x + 1 for b = 10**k. Graded against the 60 digit reference, not against itself."""
    rows = []
    for k in exponents:
        b = float(f"1e{k}")
        truth_small, _ = _high_precision_roots(a, b, c)
        naive = naive_small_root(a, b, c)
        stable = stable_small_root(a, b, c)
        discriminant = b * b - 4.0 * a * c
        rows.append({
            "k": k,
            "b": b,
            "true_small_root": float(truth_small),
            "naive": naive,
            "naive_bits": bits.bit_string(naive),
            "naive_digits": bits.significant_decimal_digits(naive, truth_small),
            "stable": stable,
            "stable_digits": bits.significant_decimal_digits(stable, truth_small),
            "naive_ulps": bits.ulp_distance(naive, float(truth_small)),
            "stable_ulps": bits.ulp_distance(stable, float(truth_small)),
            # When 4ac drops below half an ulp of b*b the subtraction returns b*b unchanged and
            # the discriminant has lost c entirely, before either formula gets a look at it.
            "discriminant_collapsed": discriminant == b * b,
        })
    return rows


def discriminant_collapse_point(a: float = 1.0, c: float = 1.0) -> dict:
    """The smallest b of the form 10**(k/8) at which `b*b - 4ac` rounds back to `b*b`.

    Searched rather than derived, so the number on the page is one the machine produced. The grid
    is eighths of a decade, which is fine enough to locate the transition to within 4 percent.
    """
    step = 0
    while step < 8 * 30:
        b = 10.0 ** (step / 8.0)
        if b * b - 4.0 * a * c == b * b and b * b != math.inf:
            return {
                "b": b,
                "b_squared": b * b,
                "four_ac": 4.0 * a * c,
                "ulp_of_b_squared": math.ulp(b * b),
                "grid": "10**(k/8)",
                "steps_searched": step + 1,
            }
        step += 1
    raise RuntimeError("the discriminant never collapsed on the search grid, which cannot happen "
                       "on binary64; the search or the arithmetic is broken")


def the_classic() -> dict:
    """Why 0.1 + 0.2 is not 0.3, answered with the exact values rather than with a shrug.

    None of the three decimals exists as a double. The sum of the two doubles that stand in for
    0.1 and 0.2 is not the double that stands in for 0.3, and it misses by one representable
    step. All of that is exact rational arithmetic below; nothing is rounded to make the point.
    """
    a, b, c = 0.1, 0.2, 0.3
    total = a + b
    exact_total = Fraction(a) + Fraction(b)
    return {
        "a_exact": bits.exact_decimal(a),
        "b_exact": bits.exact_decimal(b),
        "c_exact": bits.exact_decimal(c),
        "sum": total,
        "sum_exact": bits.exact_decimal(total),
        "sum_equals_c": total == c,
        "sum_bits": bits.bit_string(total),
        "c_bits": bits.bit_string(c),
        "ulps_apart": bits.ulp_distance(total, c),
        # a + b is itself rounded: the exact sum of the two doubles is not a double either.
        "rounding_of_the_addition": float(exact_total - Fraction(total)),
        "residual_vs_three_tenths": float(Fraction(total) - Fraction(3, 10)),
        "c_residual_vs_three_tenths": float(Fraction(c) - Fraction(3, 10)),
    }
