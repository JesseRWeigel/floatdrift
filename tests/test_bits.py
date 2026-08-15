"""Tests for the bit level view. Every expected value here is a published IEEE 754 constant."""

from __future__ import annotations

import math
import unittest
from fractions import Fraction
from unittest import mock

from floatdrift import bits


class TestBitPatterns(unittest.TestCase):
    def test_known_encodings(self):
        # These four are in every reference on binary64 and none of them come from this code.
        self.assertEqual(bits.bits(1.0), 0x3FF0000000000000)
        self.assertEqual(bits.bits(2.0), 0x4000000000000000)
        self.assertEqual(bits.bits(0.5), 0x3FE0000000000000)
        self.assertEqual(bits.bits(-0.0), 0x8000000000000000)

    def test_one_tenth_is_the_famous_repeating_pattern(self):
        self.assertEqual(bits.bit_string(0.1),
                         "0 01111111011 1001100110011001100110011001100110011001100110011010")

    def test_round_trips(self):
        for value in (0.0, 1.0, -3.75, 1e300, 5e-324, math.pi):
            self.assertEqual(bits.from_bits(bits.bits(value)), value)

    def test_fields_of_one(self):
        self.assertEqual(bits.fields(1.0), {"sign": 0, "biased_exponent": 1023, "mantissa": 0})

    def test_fields_of_negative_two(self):
        self.assertEqual(bits.fields(-2.0), {"sign": 1, "biased_exponent": 1024, "mantissa": 0})


class TestTrailingZeros(unittest.TestCase):
    def test_powers_of_two_have_an_empty_mantissa(self):
        self.assertEqual(bits.trailing_zero_bits(1.0), 52)
        self.assertEqual(bits.trailing_zero_bits(1024.0), 52)

    def test_a_value_needing_every_bit_has_none(self):
        # 1 + 2**-52 is the smallest double above 1, so its lowest mantissa bit is set.
        self.assertEqual(bits.trailing_zero_bits(1.0 + 2.0 ** -52), 0)

    def test_cancellation_leaves_a_measurable_hole(self):
        # (1 + 1e-10) - 1 keeps 15 of its 52 mantissa bits. The rest were never computed.
        operands = [1.0, 1e-10]
        computed = (operands[0] + operands[1]) - operands[0]
        self.assertEqual(bits.trailing_zero_bits(computed), 37)


class TestUlpDistance(unittest.TestCase):
    def test_adjacent_doubles_are_one_apart(self):
        self.assertEqual(bits.ulp_distance(1.0, 1.0 + 2.0 ** -52), 1)
        self.assertEqual(bits.ulp_distance(0.1, math.nextafter(0.1, 2.0)), 1)

    def test_identical_values_are_zero_apart(self):
        self.assertEqual(bits.ulp_distance(math.pi, math.pi), 0)

    def test_the_two_zeros_are_the_same_point(self):
        self.assertEqual(bits.ulp_distance(-0.0, 0.0), 0)

    def test_it_counts_across_the_sign_boundary(self):
        # One step below zero, one step above: three points, two steps.
        below = math.nextafter(0.0, -1.0)
        above = math.nextafter(0.0, 1.0)
        self.assertEqual(bits.ulp_distance(below, above), 2)

    def test_negative_values_are_ordered_correctly(self):
        self.assertEqual(bits.ulp_distance(-1.0, -1.0 - 2.0 ** -52), 1)
        self.assertGreater(bits.ulp_distance(-1.0, 1.0), bits.ulp_distance(-1.0, -2.0))

    def test_a_float_subtraction_would_report_zero_here(self):
        # The reason this is done on integers. The difference of two adjacent doubles near 1e300
        # is a real quantity, but dividing it by an ulp in floating point is itself rounded.
        left = 1e300
        right = math.nextafter(left, math.inf)
        self.assertEqual(bits.ulp_distance(left, right), 1)
        self.assertNotEqual(left, right)


class TestExactValues(unittest.TestCase):
    def test_a_double_is_a_rational(self):
        self.assertEqual(bits.exact(0.5), Fraction(1, 2))
        self.assertEqual(bits.exact(0.1), Fraction(3602879701896397, 36028797018963968))

    def test_the_exact_decimal_of_one_tenth(self):
        self.assertEqual(bits.exact_decimal(0.1),
                         "0.1000000000000000055511151231257827021181583404541015625")

    def test_exact_decimal_truncates_on_request(self):
        self.assertEqual(bits.exact_decimal(0.1, limit=10), "0.10000000...")


class TestSignificantDigits(unittest.TestCase):
    def test_a_bit_exact_answer_is_capped(self):
        self.assertEqual(bits.significant_decimal_digits(0.5, Fraction(1, 2)), 17.0)

    def test_one_part_in_a_thousand_is_three_digits(self):
        self.assertAlmostEqual(
            bits.significant_decimal_digits(1.001, Fraction(1)), 3.0, places=2)

    def test_being_wrong_by_the_whole_value_scores_zero_not_minus_zero(self):
        digits = bits.significant_decimal_digits(0.0, Fraction(1, 1000))
        self.assertEqual(digits, 0.0)
        self.assertEqual(math.copysign(1.0, digits), 1.0)

    def test_it_is_relative_and_not_absolute(self):
        # Same absolute error, references a million apart. A relative measure must disagree.
        near = bits.significant_decimal_digits(1.0 + 1e-6, Fraction(1))
        far = bits.significant_decimal_digits(1e6 + 1e-6, Fraction(10 ** 6))
        self.assertAlmostEqual(near, 6.0, places=3)
        self.assertAlmostEqual(far, 12.0, places=3)

    def test_it_survives_a_ratio_no_float_could_hold(self):
        # 10**-400 is zero as a double, so a float() anywhere in this path would report inf
        # digits. The exponents in the quadratic sweep are nowhere near this, and a measure that
        # silently breaks outside its tested range is how a wrong number reaches a page.
        digits = bits.significant_decimal_digits(1.0, Fraction(1) + Fraction(10) ** -400)
        self.assertGreater(digits, 16.9)

    def test_a_zero_reference_is_refused_with_a_reason(self):
        with self.assertRaises(ValueError) as caught:
            bits.significant_decimal_digits(1.0, Fraction(0))
        self.assertIn("nonzero reference", str(caught.exception))


class TestPlatformGuard(unittest.TestCase):
    def test_this_machine_passes_and_says_what_it_checked(self):
        facts = bits.assert_ieee754_double()
        self.assertEqual(facts["mant_dig"], 53)
        self.assertEqual(facts["radix"], 2)
        self.assertEqual(facts["rounds"], 1)

    def test_it_refuses_a_forty_bit_significand(self):
        # The guard is dormant on any machine this will ever run on, so the only way to know it
        # would fire is to give it something to fire at.
        broken = mock.Mock(mant_dig=40, radix=2, rounds=1, dig=11, max_exp=1024,
                          epsilon=2.220446049250313e-16)
        with mock.patch.object(bits.sys, "float_info", broken):
            with self.assertRaises(RuntimeError) as caught:
                bits.assert_ieee754_double()
        self.assertIn("significand is 40 bits, not 53", str(caught.exception))
        self.assertIn("IEEE 754 binary64", str(caught.exception))

    def test_it_refuses_a_decimal_radix(self):
        broken = mock.Mock(mant_dig=53, radix=10, rounds=1, dig=15, max_exp=1024,
                          epsilon=2.220446049250313e-16)
        with mock.patch.object(bits.sys, "float_info", broken):
            with self.assertRaises(RuntimeError) as caught:
                bits.assert_ieee754_double()
        self.assertIn("float radix is 10, not 2", str(caught.exception))

    def test_it_refuses_a_rounding_mode_that_is_not_to_nearest(self):
        broken = mock.Mock(mant_dig=53, radix=2, rounds=0, dig=15, max_exp=1024,
                          epsilon=2.220446049250313e-16)
        with mock.patch.object(bits.sys, "float_info", broken):
            with self.assertRaises(RuntimeError) as caught:
                bits.assert_ieee754_double()
        self.assertIn("rounding mode is 0", str(caught.exception))


class TestConstantFolding(unittest.TestCase):
    def test_the_three_routes_agree_bit_for_bit(self):
        facts = bits.folding_is_faithful()
        self.assertTrue(facts["agree"])
        self.assertEqual(facts["folded_bits"], facts["runtime_bits"])
        self.assertEqual(facts["runtime_bits"], facts["late_bits"])

    def test_the_compiler_does_not_rescue_a_cancellation(self):
        # If CPython folded at extended precision, 1e16 + 1.0 - 1e16 written as a literal would
        # come out 1.0 while the run time version came out 0.0, and every cancellation figure in
        # this project would be describing the compiler.
        facts = bits.folding_is_faithful()
        self.assertTrue(facts["cancellation_survives_folding"])
        self.assertEqual(facts["big_folded"], 0.0)
        self.assertEqual(facts["big_runtime"], 0.0)

    def test_the_folded_value_is_the_one_the_bits_say(self):
        facts = bits.folding_is_faithful()
        self.assertEqual(bits.bits(facts["value"]), facts["runtime_bits"])
        self.assertEqual(bits.bit_string(facts["value"])[-37:], "0" * 37)


if __name__ == "__main__":
    unittest.main()
