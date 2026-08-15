"""Tests for the ground truth. If these are wrong, every error in this project is wrong."""

from __future__ import annotations

import math
import unittest
from fractions import Fraction
from unittest import mock

from floatdrift import datasets, exact, summation


class TestExactSum(unittest.TestCase):
    def test_the_fast_path_and_the_fraction_path_agree(self):
        # The fast path is integers over a common power of two. The slow path is the obvious
        # Fraction loop. They share no arithmetic, so agreement is evidence rather than a
        # tautology, and disagreement means the speed change cost accuracy.
        for name in ("uniform", "loguniform", "cancelling_wide", "harmonic", "alternating"):
            for n in (7, 64, 513):
                values = datasets.generate(name, n, 0)
                with self.subTest(dataset=name, n=n):
                    self.assertEqual(exact.exact_sum(values), exact.slow_exact_sum(values))

    def test_it_is_exact_where_a_double_is_not(self):
        # 2**53 + 1 is not representable, so a float sum of these three gives 2**53.
        values = (2.0 ** 53, 1.0, 0.0)
        self.assertEqual(exact.exact_sum(values), Fraction(2 ** 53 + 1))
        self.assertEqual(summation.naive(values), 2.0 ** 53)

    def test_the_repeating_tenth_sums_exactly(self):
        # Ten copies of the double nearest 0.1 do not add up to 1, and this says by how much.
        values = (0.1,) * 10
        total = exact.exact_sum(values)
        self.assertEqual(total, Fraction(0.1) * 10)
        self.assertNotEqual(total, 1)
        self.assertEqual(float(total - 1), 5.551115123125783e-17)

    def test_an_empty_input_sums_to_zero(self):
        self.assertEqual(exact.exact_sum(()), Fraction(0))

    def test_mixed_magnitudes_keep_every_low_bit(self):
        values = (1e16, 1.0, -1e16)
        self.assertEqual(exact.exact_sum(values), Fraction(1))


class TestFsumAgreement(unittest.TestCase):
    def test_fsum_lands_on_the_correctly_rounded_answer(self):
        # math.fsum is documented as correctly rounded. If the exact path here were wrong, this
        # would be the check that noticed, which is why it runs on every dataset.
        for name in datasets.DATASETS:
            for n in (13, 128, 1000):
                values = datasets.generate(name, n, 1)
                agreed, got, rounded = exact.check_fsum_agrees(values)
                with self.subTest(dataset=name, n=n):
                    self.assertTrue(agreed, f"fsum {got!r} against exact {rounded!r}")

    def test_a_result_one_step_off_is_rejected(self):
        # The check cannot be exercised by real data, because math.fsum is never wrong. So fsum
        # is replaced by a value one representable step from the exact answer, which is the
        # smallest possible error and the one a tolerance would wave through. Without this, a
        # check written as `abs(got - rounded) < 1e-9` passes forever and the cross check that
        # guards the entire exact reference is decorative.
        values = datasets.cancelling_wide(256, 0)
        correct = exact.to_nearest_double(exact.exact_sum(values))
        off_by_one = math.nextafter(correct, math.inf)
        self.assertNotEqual(off_by_one, correct)
        with mock.patch.object(exact.math, "fsum", return_value=off_by_one):
            agreed, got, rounded = exact.check_fsum_agrees(values)
        self.assertEqual(got, off_by_one)
        self.assertEqual(rounded, correct)
        self.assertFalse(agreed, "a result one representable step from the exact answer was "
                                 "accepted, so this is a tolerance and not a comparison")

    def test_the_check_is_bit_exact_and_not_approximate(self):
        # A tolerance here would let the exact path be one ulp wrong forever without complaint.
        values = (1.0, 2.0 ** -52)
        agreed, got, rounded = exact.check_fsum_agrees(values)
        self.assertTrue(agreed)
        self.assertEqual(exact.ulp_error(got, exact.exact_sum(values)), 0.0)
        nudged = math.nextafter(rounded, math.inf)
        self.assertNotEqual(nudged, rounded)
        self.assertEqual(exact.ulp_error(nudged, exact.exact_sum(values)), 1.0)


class TestErrorMeasures(unittest.TestCase):
    def test_relative_error_of_an_exact_answer_is_zero(self):
        self.assertEqual(exact.relative_error(0.5, Fraction(1, 2)), 0.0)

    def test_relative_error_is_a_ratio(self):
        self.assertAlmostEqual(exact.relative_error(1.1, Fraction(1)), 0.1, places=12)
        self.assertAlmostEqual(exact.relative_error(110.0, Fraction(100)), 0.1, places=12)

    def test_relative_error_uses_the_magnitude_of_the_reference(self):
        # Without the abs() a negative reference makes every error negative, and an error that
        # can be negative is not an error.
        self.assertAlmostEqual(exact.relative_error(-1.1, Fraction(-1)), 0.1, places=12)
        self.assertGreaterEqual(exact.relative_error(-0.9, Fraction(-1)), 0.0)

    def test_a_zero_reference_is_refused_and_says_what_to_use(self):
        with self.assertRaises(ValueError) as caught:
            exact.relative_error(1.0, Fraction(0))
        self.assertIn("undefined", str(caught.exception))
        self.assertIn("ulp_error", str(caught.exception))

    def test_a_non_finite_result_is_refused_rather_than_measured(self):
        with self.assertRaises(ValueError) as caught:
            exact.absolute_error(math.inf, Fraction(1))
        self.assertIn("non-finite", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            exact.absolute_error(math.nan, Fraction(1))
        self.assertIn("non-finite", str(caught.exception))

    def test_ulp_error_is_scaled_by_the_gap_at_the_answer(self):
        # One ulp at 1.0 is 2**-52; one ulp at 1e300 is enormous. The same relative error is a
        # different absolute error, and the same absolute error is a different ulp error.
        self.assertAlmostEqual(exact.ulp_error(1.0 + 2.0 ** -52, Fraction(1)), 1.0, places=9)
        self.assertAlmostEqual(exact.ulp_error(1.0 + 2.0 ** -51, Fraction(1)), 2.0, places=9)

    def test_correct_rounding_is_at_most_half_an_ulp(self):
        # The definition, checked on data rather than quoted. Every fsum result on every dataset
        # has to be inside half an ulp of the exact answer or "correctly rounded" means nothing.
        worst = 0.0
        for name in datasets.DATASETS:
            for n in (31, 256, 2048):
                values = datasets.generate(name, n, 2)
                worst = max(worst, exact.ulp_error(summation.fsum(values),
                                                   exact.exact_sum(values)))
        self.assertLessEqual(worst, 0.5)
        self.assertGreater(worst, 0.0, "no dataset produced a rounding at all, so the bound "
                                       "above was never actually tested")


class TestConditionNumber(unittest.TestCase):
    def test_all_positive_terms_are_perfectly_conditioned(self):
        self.assertEqual(exact.condition_number((1.0, 2.0, 3.0)), 1.0)
        self.assertEqual(exact.condition_number(datasets.uniform(64, 0)), 1.0)

    def test_cancellation_raises_it(self):
        # Terms of size 1 summing to 1e-6 give a condition number of about 2e6.
        self.assertAlmostEqual(exact.condition_number((1.0, -1.0 + 1e-6)), 2.0 / 1e-6, delta=10)

    def test_the_absolute_values_are_taken_before_summing(self):
        # Drop the abs() and every condition number collapses to 1.
        self.assertGreater(exact.condition_number((1.0, -1.0, 1e-6)), 1e5)

    def test_a_total_of_exactly_zero_is_infinite(self):
        self.assertEqual(exact.condition_number((1.0, -1.0)), math.inf)


class TestNearestDouble(unittest.TestCase):
    def test_it_rounds_half_to_even(self):
        # Exactly halfway between 2**53 and 2**53+2. Round half to even picks 2**53.
        halfway = Fraction(2 ** 53) + Fraction(1)
        self.assertEqual(exact.to_nearest_double(halfway), 2.0 ** 53)
        # And halfway between 2**53+2 and 2**53+4 picks 2**53+4, the even one.
        self.assertEqual(exact.to_nearest_double(Fraction(2 ** 53 + 3)), float(2 ** 53 + 4))

    def test_an_exactly_representable_rational_comes_back_unchanged(self):
        self.assertEqual(Fraction(exact.to_nearest_double(Fraction(0.1))), Fraction(0.1))


if __name__ == "__main__":
    unittest.main()
