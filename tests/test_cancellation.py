"""Tests for the cancellation measurements, pinned on bit patterns rather than on tolerances.

The specific trap here: a test written as `assertAlmostEqual(computed, x)` passes whether or not
any digits were lost, because "almost equal" is exactly what a catastrophic cancellation gives
you. So the assertions below are on bit patterns, on counts of zero mantissa bits, and on
identities like "the result is exactly 0.0", none of which a tolerance can absorb.
"""

from __future__ import annotations

import decimal
import math
import unittest
from fractions import Fraction

from floatdrift import bits, cancellation


class TestOnePlusXMinusOne(unittest.TestCase):
    def setUp(self):
        self.rows = {row["k"]: row for row in cancellation.one_plus_x_minus_one()}

    def test_the_sweep_covers_the_whole_collapse(self):
        self.assertEqual(sorted(self.rows), list(range(1, 18)))

    def test_digits_fall_as_x_shrinks(self):
        digits = [self.rows[k]["correct_digits"] for k in sorted(self.rows)]
        self.assertGreater(digits[0], 14.0)
        self.assertEqual(digits[-1], 0.0)
        # Monotone to within the raggedness of where each power of ten lands between two
        # doubles. Asserting strict monotonicity would be asserting a coincidence.
        self.assertGreater(digits[0], digits[8])
        self.assertGreater(digits[8], digits[14])

    def test_the_result_at_1e_minus_16_is_exactly_zero(self):
        # 1 + 1e-16 rounds back to 1, so the subtraction returns a true, exact, useless zero.
        row = self.rows[16]
        self.assertEqual(row["computed"], 0.0)
        self.assertEqual(row["correct_digits"], 0.0)
        self.assertEqual(row["ulps_from_x"], 4367597403136100796)

    def test_the_bits_show_the_hole(self):
        row = self.rows[10]
        self.assertEqual(row["trailing_zero_bits"], 37)
        self.assertEqual(row["computed_bits"].replace(" ", "")[-37:], "0" * 37)
        self.assertAlmostEqual(row["correct_digits"], 7.082282536105523, places=9)

    def test_the_reference_is_the_decimal_and_not_the_double(self):
        # Grading against float(1e-10) would credit the subtraction with the input's own
        # rounding and report more correct digits than the operation earned.
        row = self.rows[10]
        self.assertEqual(row["correct_digits"],
                         bits.significant_decimal_digits(row["computed"], Fraction(10) ** -10))
        self.assertNotEqual(row["correct_digits"],
                            bits.significant_decimal_digits(row["computed"],
                                                            Fraction(row["x"])))

    def test_the_operands_are_not_compile_time_constants(self):
        # The whole sweep would be measuring CPython's peephole optimiser if they were, so the
        # measurement that says the optimiser is faithful runs alongside it.
        facts = bits.folding_is_faithful()
        self.assertTrue(facts["agree"])
        self.assertEqual(self.rows[10]["computed"], facts["value"])


class TestQuadratic(unittest.TestCase):
    def setUp(self):
        self.rows = {row["k"]: row for row in cancellation.quadratic_sweep()}

    def test_the_reference_is_right(self):
        # x**2 + 10x + 1 has roots -5 +- sqrt(24), checked against Decimal at high precision
        # rather than against either formula under test.
        small, large = cancellation._high_precision_roots(1.0, 10.0, 1.0)
        with decimal.localcontext() as context:
            context.prec = 50
            expected = -5 + decimal.Decimal(24).sqrt()
        self.assertAlmostEqual(float(small), float(expected), places=15)
        self.assertAlmostEqual(float(small * large), 1.0, places=15)

    def test_a_reference_at_double_precision_would_not_be_a_reference(self):
        # 60 digits is not decoration. At 16 the reference is as wrong as the thing it grades.
        self.assertEqual(cancellation.REFERENCE_DIGITS, 60)
        small, _ = cancellation._high_precision_roots(1.0, 1e12, 1.0)
        self.assertGreater(len(str(abs(small.numerator))), 20)

    def test_the_stable_form_keeps_its_digits_all_the_way_across(self):
        for k, row in self.rows.items():
            with self.subTest(b=f"1e{k}"):
                self.assertGreater(row["stable_digits"], 15.0)
                self.assertLessEqual(row["stable_ulps"], 2)

    def test_the_naive_form_loses_them(self):
        self.assertGreater(self.rows[1]["naive_digits"], 14.0)
        self.assertLess(self.rows[7]["naive_digits"], 3.0)
        self.assertEqual(self.rows[9]["naive_digits"], 0.0)

    def test_the_naive_root_is_exactly_zero_once_the_discriminant_collapses(self):
        # Not "close to zero". The textbook formula returns the float 0.0 for a root whose true
        # value is about -1e-9, and nothing in the result says so.
        row = self.rows[9]
        self.assertEqual(row["naive"], 0.0)
        self.assertEqual(bits.bits(row["naive"]), 0)
        self.assertTrue(row["discriminant_collapsed"])
        self.assertAlmostEqual(row["true_small_root"], -1e-9, places=15)
        self.assertAlmostEqual(row["stable"], -1e-9, places=15)

    def test_the_collapse_starts_where_the_search_says(self):
        collapsed = sorted(k for k, row in self.rows.items() if row["discriminant_collapsed"])
        self.assertEqual(collapsed, [9, 10, 11, 12])
        found = cancellation.discriminant_collapse_point()
        self.assertLess(found["b"], 1e9)
        self.assertGreater(found["b"], 1e8)
        self.assertAlmostEqual(found["b"], 237137370.56616554, places=6)

    def test_the_collapse_is_the_half_ulp_rule_and_not_a_coincidence(self):
        found = cancellation.discriminant_collapse_point()
        # 4ac at or below half the gap between doubles at b*b cannot change b*b.
        self.assertLessEqual(found["four_ac"], found["ulp_of_b_squared"] / 2)
        self.assertEqual(found["b"] * found["b"] - found["four_ac"], found["b_squared"])

    def test_a_complex_root_case_is_refused_rather_than_measured(self):
        with self.assertRaises(ValueError) as caught:
            cancellation._high_precision_roots(1.0, 1.0, 1.0)
        self.assertIn("complex roots", str(caught.exception))

    def test_the_two_formulas_are_the_same_algebra(self):
        # They agree to within a rounding where nothing cancels, so the gap at large b is the
        # cancellation and not two different problems being solved.
        self.assertLessEqual(bits.ulp_distance(cancellation.naive_small_root(1.0, 3.0, 1.0),
                                               cancellation.stable_small_root(1.0, 3.0, 1.0)), 1)

    def test_the_stable_form_adds_like_signs(self):
        # Flip that addition to a subtraction and the cancellation comes straight back, and at
        # b = 1e9 it comes back so completely that the denominator is exactly zero. The stable
        # form is not a better approximation of the same expression; it is a different
        # expression, chosen so that no two nearly equal numbers are ever subtracted.
        for k in (9, 12):
            with self.subTest(b=f"1e{k}"):
                b = float(f"1e{k}")
                root = math.sqrt(b * b - 4.0)
                self.assertEqual(-0.5 * (b - math.copysign(root, b)), 0.0)
                self.assertNotEqual(-0.5 * (b + math.copysign(root, b)), 0.0)
                with self.assertRaises(ZeroDivisionError):
                    1.0 / (-0.5 * (b - math.copysign(root, b)))


class TestTheClassic(unittest.TestCase):
    def setUp(self):
        self.facts = cancellation.the_classic()

    def test_none_of_the_three_decimals_exists(self):
        self.assertEqual(self.facts["a_exact"],
                         "0.1000000000000000055511151231257827021181583404541015625")
        self.assertEqual(self.facts["c_exact"],
                         "0.299999999999999988897769753748434595763683319091796875")
        self.assertNotEqual(self.facts["c_exact"], "0.3")

    def test_the_sum_misses_by_one_representable_step(self):
        self.assertFalse(self.facts["sum_equals_c"])
        self.assertEqual(self.facts["ulps_apart"], 1)
        self.assertEqual(self.facts["sum"], 0.30000000000000004)

    def test_the_addition_itself_rounded(self):
        # Even the exact sum of the two doubles standing in for 0.1 and 0.2 is not a double.
        self.assertNotEqual(self.facts["rounding_of_the_addition"], 0.0)
        self.assertAlmostEqual(self.facts["rounding_of_the_addition"], -2.7755575615628914e-17,
                               places=25)

    def test_the_double_for_three_tenths_is_below_three_tenths_and_the_sum_is_above(self):
        self.assertLess(self.facts["c_residual_vs_three_tenths"], 0.0)
        self.assertGreater(self.facts["residual_vs_three_tenths"], 0.0)


if __name__ == "__main__":
    unittest.main()
