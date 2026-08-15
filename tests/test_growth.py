"""Tests for the fit, on data whose exponent is known because it was constructed.

A fitting routine is the easiest place in a measurement project to publish a number that came
from nowhere. Every case here feeds in a curve whose exponent is known exactly and requires the
fit to recover it, including the cases where the honest answer is a refusal.
"""

from __future__ import annotations

import math
import unittest

from floatdrift import datasets, growth


class TestRms(unittest.TestCase):
    def test_it_is_the_square_root_of_the_mean_square(self):
        self.assertEqual(growth.rms([3.0, 4.0]), math.sqrt(12.5))
        self.assertEqual(growth.rms([2.0, 2.0, 2.0]), 2.0)

    def test_it_is_not_the_plain_mean(self):
        # RMS of 0 and 10 is about 7.07; the mean is 5. A fit built on the mean would report a
        # different intercept and, on skewed trials, a different exponent.
        self.assertAlmostEqual(growth.rms([0.0, 10.0]), 7.0710678, places=6)

    def test_an_empty_input_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            growth.rms([])
        self.assertIn("empty", str(caught.exception))


class TestFit(unittest.TestCase):
    def test_it_recovers_an_exact_square_law(self):
        sizes = [1, 10, 100, 1000, 10000]
        errors = [3.0 * n ** 2 for n in sizes]
        fit = growth.fit_power_law(sizes, errors)
        self.assertAlmostEqual(fit.exponent, 2.0, places=10)
        self.assertAlmostEqual(fit.intercept, math.log10(3.0), places=10)
        self.assertAlmostEqual(fit.r_squared, 1.0, places=12)
        self.assertLess(fit.max_residual, 1e-12)

    def test_it_recovers_a_square_root_law(self):
        sizes = [2 ** k for k in range(4, 16)]
        errors = [1e-16 * math.sqrt(n) for n in sizes]
        fit = growth.fit_power_law(sizes, errors)
        self.assertAlmostEqual(fit.exponent, 0.5, places=10)

    def test_a_flat_curve_gives_a_zero_exponent(self):
        sizes = [2 ** k for k in range(4, 16)]
        fit = growth.fit_power_law(sizes, [2.2e-16] * len(sizes))
        self.assertAlmostEqual(fit.exponent, 0.0, places=12)
        self.assertEqual(fit.r_squared, 0.0)

    def test_r_squared_falls_when_the_law_does_not_describe_the_data(self):
        # A sawtooth around a flat line. A fit that reports R-squared near 1 here is reporting a
        # constant rather than a goodness of fit.
        sizes = [2 ** k for k in range(4, 16)]
        errors = [1e-16 * (3.0 if index % 2 else 1.0) for index in range(len(sizes))]
        fit = growth.fit_power_law(sizes, errors)
        self.assertLess(fit.r_squared, 0.1)
        self.assertGreater(fit.max_residual, 0.1)

    def test_predict_inverts_the_fit(self):
        sizes = [1, 10, 100, 1000]
        fit = growth.fit_power_law(sizes, [5.0 * n ** 1.5 for n in sizes])
        self.assertAlmostEqual(fit.predict(100), 5.0 * 100 ** 1.5, places=6)

    def test_zero_errors_are_dropped_and_counted_rather_than_floored(self):
        sizes = [1, 10, 100, 1000]
        fit = growth.fit_power_law(sizes, [0.0, 10.0, 100.0, 1000.0])
        self.assertEqual(fit.skipped_zero, 1)
        self.assertEqual(fit.points, 3)
        self.assertAlmostEqual(fit.exponent, 1.0, places=10)

    def test_an_all_exact_curve_is_refused_with_an_actionable_message(self):
        with self.assertRaises(ValueError) as caught:
            growth.fit_power_law([1, 10, 100, 1000], [0.0, 0.0, 0.0, 0.0])
        message = str(caught.exception)
        self.assertIn("at least 3 sizes with a nonzero error", message)
        self.assertIn("4 of 4 sizes were exactly right", message)

    def test_a_non_finite_error_is_refused_rather_than_fitted(self):
        with self.assertRaises(ValueError) as caught:
            growth.fit_power_law([1, 10, 100], [1.0, math.inf, 3.0])
        self.assertIn("non-finite error at n=10", str(caught.exception))

    def test_mismatched_lengths_are_refused(self):
        with self.assertRaises(ValueError) as caught:
            growth.fit_power_law([1, 2, 3], [1.0, 2.0])
        self.assertIn("3 sizes against 2 errors", str(caught.exception))

    def test_a_single_repeated_size_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            growth.fit_power_law([10, 10, 10], [1.0, 2.0, 3.0])
        self.assertIn("nothing to fit", str(caught.exception))

    def test_as_dict_carries_the_caveats_and_not_only_the_exponent(self):
        fit = growth.fit_power_law([1, 10, 100], [1.0, 10.0, 100.0])
        self.assertEqual(sorted(fit.as_dict()),
                         ["exponent", "intercept", "max_residual", "points", "r_squared",
                          "skipped_zero"])


class TestGrowthRatio(unittest.TestCase):
    def test_it_is_last_over_first(self):
        self.assertEqual(growth.growth_ratio([2.0, 4.0, 8.0]), 4.0)

    def test_it_is_not_first_over_last(self):
        self.assertNotEqual(growth.growth_ratio([2.0, 8.0]), 4.0 ** -1)
        self.assertLess(growth.growth_ratio([8.0, 2.0]), 1.0)

    def test_growing_from_exactly_zero_is_infinite(self):
        self.assertEqual(growth.growth_ratio([0.0, 1.0]), math.inf)
        self.assertEqual(growth.growth_ratio([0.0, 0.0]), 1.0)

    def test_one_point_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            growth.growth_ratio([1.0])
        self.assertIn("at least two sizes", str(caught.exception))


class TestSeeding(unittest.TestCase):
    """The seed is part of the measurement, so it gets tested like one."""

    def test_the_same_cell_is_the_same_numbers_every_time(self):
        self.assertEqual(datasets.uniform(8, 0), datasets.uniform(8, 0))

    def test_different_trials_are_different_numbers(self):
        # Drop the trial from the seed derivation and every trial becomes the same draw, which
        # makes an RMS over nine trials a very confident report of one sample.
        self.assertNotEqual(datasets.uniform(8, 0), datasets.uniform(8, 1))

    def test_different_datasets_do_not_share_a_stream(self):
        self.assertNotEqual(datasets.uniform(8, 0), datasets.cancelling(8, 0)[:8])

    def test_the_seed_is_pinned_to_a_published_value(self):
        # If the seed changes, every number in docs/measured.json changes, so it is asserted
        # here rather than left to be noticed as an unexplained diff on the page.
        self.assertEqual(datasets.BASE_SEED, "floatdrift-2026-08-15")
        self.assertEqual(datasets.uniform(3, 0),
                         (0.10273058549741143, 0.5469426644713543, 0.004290923352473275))

    def test_size_is_part_of_the_derivation(self):
        # Otherwise the first eight values at n=8 and at n=1024 would be identical and the sweep
        # would be measuring nested prefixes rather than independent draws.
        self.assertNotEqual(datasets.uniform(8, 0), datasets.uniform(1024, 0)[:8])

    def test_the_deterministic_series_ignore_the_trial(self):
        self.assertEqual(datasets.harmonic(16, 0), datasets.harmonic(16, 7))
        self.assertEqual(datasets.alternating(16, 0), datasets.alternating(16, 7))

    def test_permutations_are_shuffles_of_the_same_multiset(self):
        base = datasets.uniform(32, 0)
        orders = datasets.permutations_of(base, 12, "test")
        self.assertEqual(len(orders), 12)
        for order in orders:
            self.assertEqual(sorted(order), sorted(base))
        self.assertGreater(len({order for order in orders}), 1)

    def test_permutations_are_reproducible(self):
        base = datasets.uniform(32, 0)
        self.assertEqual(datasets.permutations_of(base, 5, "test"),
                         datasets.permutations_of(base, 5, "test"))
        self.assertNotEqual(datasets.permutations_of(base, 5, "test"),
                            datasets.permutations_of(base, 5, "other"))

    def test_an_unknown_dataset_is_refused_by_name(self):
        with self.assertRaises(KeyError) as caught:
            datasets.generate("gaussian", 8, 0)
        self.assertIn("unknown dataset 'gaussian'", str(caught.exception))
        self.assertIn("cancelling_wide", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
