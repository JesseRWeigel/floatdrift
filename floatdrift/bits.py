"""What a double actually is, read out of its 64 bits rather than described.

Everything else in this package measures error against an exact reference. This module is the
part that can be checked by eye: the bit pattern, the exact rational value those bits stand for,
and the integer distance between two doubles. If a claim on the published page is about digits
being lost, the bits here are where it comes from.

Two things are guarded rather than assumed.

`assert_ieee754_double` refuses to run on an interpreter whose floats are not binary64 with
round-to-nearest. Everything downstream is calibrated in units of 2**-52, and on a platform where
that is wrong every number this project prints would be wrong quietly.

`folding_is_faithful` answers the question that makes the cancellation section trustworthy: does
the interpreter evaluate a constant expression at a precision the running program never sees.
CPython's peephole optimiser really does fold `(1.0 + 1e-10) - 1.0` at compile time, so the
answer matters. It is measured by computing the same expression three ways, one of which cannot
be folded because its operands only exist at run time, and comparing the raw bits.
"""

from __future__ import annotations

import decimal
import struct
import sys
from fractions import Fraction

SIGN_BIT = 1 << 63
MANTISSA_BITS = 52
MANTISSA_MASK = (1 << MANTISSA_BITS) - 1
EXPONENT_MASK = 0x7FF


def bits(value: float) -> int:
    """The 64 bits of a double as an unsigned integer."""
    return struct.unpack(">Q", struct.pack(">d", value))[0]


def from_bits(pattern: int) -> float:
    return struct.unpack(">d", struct.pack(">Q", pattern & 0xFFFFFFFFFFFFFFFF))[0]


def bit_string(value: float) -> str:
    """`s eeeeeeeeeee mmmm...`, sign then exponent then mantissa, space separated."""
    raw = format(bits(value), "064b")
    return f"{raw[0]} {raw[1:12]} {raw[12:]}"


def fields(value: float) -> dict:
    raw = bits(value)
    return {
        "sign": raw >> 63,
        "biased_exponent": (raw >> MANTISSA_BITS) & EXPONENT_MASK,
        "mantissa": raw & MANTISSA_MASK,
    }


def trailing_zero_bits(value: float) -> int:
    """How many low mantissa bits are zero. Information a cancellation threw away shows up here.

    A double carries 52 stored mantissa bits. A result whose low 40 are zero is carrying at most
    12 bits, roughly 3.6 decimal digits, of real information about the quantity it claims to be.
    Zero and the powers of two are reported as 52 by this rule, which is correct: they really do
    have no low bits set.
    """
    mantissa = bits(value) & MANTISSA_MASK
    if mantissa == 0:
        return MANTISSA_BITS
    count = 0
    while mantissa & 1 == 0:
        mantissa >>= 1
        count += 1
    return count


def _ordered(value: float) -> int:
    """Map a double onto a monotone integer line, so subtraction counts representable steps."""
    raw = bits(value)
    if raw & SIGN_BIT:
        return -(raw & ~SIGN_BIT)
    return raw


def ulp_distance(left: float, right: float) -> int:
    """How many representable doubles lie between two values. Zero means bit identical.

    Computed on the bit patterns as integers rather than by dividing a float difference by an
    ulp, because the division is itself rounded and reports 0 for values one step apart.
    """
    return abs(_ordered(left) - _ordered(right))


def exact(value: float) -> Fraction:
    """The exact rational a double stands for. Not an approximation of it, the value itself."""
    return Fraction(value)


def exact_decimal(value: float, limit: int = 0) -> str:
    """The exact decimal expansion of a double. Every double has a finite one, base 2 divides 10.

    `limit` truncates the string for display and appends an ellipsis; 0 means the whole thing.
    """
    with decimal.localcontext() as context:
        context.prec = 80
        text = format(decimal.Decimal(value), "f")
    if limit and len(text) > limit:
        return text[:limit] + "..."
    return text


def significant_decimal_digits(approx: float, reference: Fraction) -> float:
    """-log10 of the relative error: how many decimal digits of `approx` are right.

    Returned as a float because it is a continuous quantity. A bit-exact result has no finite
    answer and is reported as 17.0, one more than a double can carry, so the value is usable in
    a chart without pretending to a precision that does not exist.
    """
    if reference == 0:
        raise ValueError("significant_decimal_digits needs a nonzero reference")
    difference = abs(Fraction(approx) - reference)
    if difference == 0:
        return 17.0
    ratio = difference / abs(reference)
    # The trailing `+ 0.0` turns -0.0 into 0.0. A result that is wrong by exactly the size of the
    # thing it is approximating, which is what a catastrophic cancellation returning 0.0 does,
    # scores -log10(1) = -0.0, and "-0.00 correct digits" in a table reads as a bug.
    return min(17.0, -_log10_fraction(ratio)) + 0.0


def _log10_fraction(value: Fraction) -> float:
    """log10 of a Fraction, computed without ever building a float that would overflow.

    The ratios this package handles run from 1e-17 to 1e0, which float() survives, but the
    cancellation sweep also produces ratios that a naive float(value) turns into 0.0 or inf.
    Splitting numerator and denominator keeps it finite for any positive Fraction.
    """
    import math

    if value <= 0:
        raise ValueError("log10 of a non-positive Fraction")
    return (_log2_big(value.numerator) - _log2_big(value.denominator)) * math.log10(2)


def _log2_big(value: int) -> float:
    """log2 of an integer too large for float(), using the bit length plus a fractional part."""
    import math

    shift = value.bit_length() - 60
    if shift <= 0:
        return math.log2(value)
    return shift + math.log2(value >> shift)


def assert_ieee754_double() -> dict:
    """Refuse to measure on a platform whose floats are not what this project assumes.

    Returns the facts it checked so they can be printed rather than trusted.
    """
    facts = {
        "mant_dig": sys.float_info.mant_dig,
        "radix": sys.float_info.radix,
        "rounds": sys.float_info.rounds,
        "dig": sys.float_info.dig,
        "epsilon_bits": bit_string(sys.float_info.epsilon),
        "max_exp": sys.float_info.max_exp,
    }
    problems = []
    if facts["radix"] != 2:
        problems.append(f"float radix is {facts['radix']}, not 2")
    if facts["mant_dig"] != 53:
        problems.append(f"significand is {facts['mant_dig']} bits, not 53")
    if facts["rounds"] != 1:
        problems.append(f"rounding mode is {facts['rounds']}, not 1 (round to nearest)")
    if facts["max_exp"] != 1024:
        problems.append(f"max exponent is {facts['max_exp']}, not 1024")
    if bits(1.0) != 0x3FF0000000000000:
        problems.append(f"1.0 is {bits(1.0):#018x}, not 0x3ff0000000000000")
    if bits(0.1) != 0x3FB999999999999A:
        problems.append(f"0.1 is {bits(0.1):#018x}, not 0x3fb999999999999a")
    if problems:
        raise RuntimeError(
            "this interpreter's floats are not IEEE 754 binary64 round-to-nearest, so every "
            "measurement below would be silently wrong: " + "; ".join(problems))
    return facts


def folding_is_faithful() -> dict:
    """Does the interpreter fold constants at a precision the running program cannot see.

    The trap this closes: a cancellation demonstration written as a literal expression can be
    evaluated by the compiler in wider arithmetic and never lose the digits it claims to lose.
    The three routes below are, in order, a compile-time constant expression, the same expression
    over values that only exist at run time, and the same expression built as a string and
    compiled after the module was compiled. If any pair disagrees in a single bit, the fold is
    not faithful and the cancellation section of this project is measuring the compiler.
    """
    folded = (1.0 + 1e-10) - 1.0

    runtime_operands = [1.0, 1e-10]
    one, tiny = runtime_operands[0], runtime_operands[1]
    runtime = (one + tiny) - one

    # The source here is a fixed literal in this file, never input, and it has to go through
    # compile/eval specifically because that is what defers it past this module's own
    # compilation. ast.literal_eval cannot be used: it refuses arithmetic, which is the point.
    late = eval(compile("(1.0 + 1e-10) - 1.0", "<folding-probe>", "eval"))  # noqa: S307

    big_folded = 1e16 + 1.0 - 1e16
    big_operands = [1e16, 1.0]
    big_runtime = big_operands[0] + big_operands[1] - big_operands[0]

    return {
        "folded_bits": bits(folded),
        "runtime_bits": bits(runtime),
        "late_bits": bits(late),
        "agree": bits(folded) == bits(runtime) == bits(late),
        "value": runtime,
        "cancellation_survives_folding": big_folded == big_runtime == 0.0,
        "big_folded": big_folded,
        "big_runtime": big_runtime,
    }
