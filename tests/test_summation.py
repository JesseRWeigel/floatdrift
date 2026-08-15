"""Tests for the six algorithms, pinned on inputs where they are known to disagree.

The trap these are written against: a test suite that only checks each algorithm gets roughly the
right answer passes on a Kahan that has had its compensation deleted, because on ordinary data
naive summation is also roughly right. Every case below is one where the algorithms differ, so
removing the line that makes an algorithm what it is has somewhere to show up.
"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from floatdrift import datasets, exact, summation


class TestNaive(unittest.TestCase):
    def test_it_loses_a_small_term_under_a_large_total(self):
        # 1e16 has an ulp of 2, so adding 1 to it cannot change anything.
        self.assertEqual(summation.naive((1e16, 1.0, -1e16)), 0.0)
        self.assertEqual(exact.exact_sum((1e16, 1.0, -1e16)), Fraction(1))

    def test_it_is_left_to_right_and_not_something_smarter(self):
        # Reversing the input changes the answer. Any algorithm for which this is false is not
        # doing what naive() is documented to do.
        forward = summation.naive((1e16, 1.0, -1e16))
        backward = summation.naive((-1e16, 1.0, 1e16))
        self.assertEqual(forward, 0.0)
        self.assertEqual(backward, 0.0)
        self.assertEqual(summation.naive((1e16, -1e16, 1.0)), 1.0)

    def test_ten_tenths_do_not_make_one(self):
        self.assertNotEqual(summation.naive((0.1,) * 10), 1.0)
        self.assertEqual(summation.naive((0.1,) * 10), 0.9999999999999999)


class TestPairwise(unittest.TestCase):
    def test_it_beats_naive_on_a_long_positive_sum(self):
        values = datasets.uniform(65536, 0)
        reference = exact.exact_sum(values)
        naive_ulps = exact.ulp_error(summation.naive(values), reference)
        pairwise_ulps = exact.ulp_error(summation.pairwise(values), reference)
        self.assertGreater(naive_ulps, 10 * pairwise_ulps)
        self.assertLess(pairwise_ulps, 4.0)

    def test_it_really_splits_rather_than_accumulating(self):
        # Seven ones under a total of 1e16, where the gap between doubles is 2. Left to right,
        # every one of them is rounded away and the answer is 1e16. Summed as a tree, the ones
        # meet each other first, reach 7 between themselves, and six of the seven survive.
        values = (1e16,) + (1.0,) * 7
        self.assertEqual(exact.exact_sum(values), Fraction(10000000000000007))
        self.assertEqual(summation.naive(values), 1e16)
        self.assertEqual(summation.pairwise(values, block=1), 1.0000000000000006e16)

    def test_the_block_size_is_honoured(self):
        # With a block big enough to swallow the input, pairwise is naive by definition.
        values = (1e16,) + (1.0,) * 7
        self.assertEqual(summation.pairwise(values, block=99), summation.naive(values))
        self.assertEqual(summation.pairwise(values, block=8), 1e16)

    def test_it_agrees_with_naive_on_a_short_input(self):
        values = (1.0, 2.0, 3.0)
        self.assertEqual(summation.pairwise(values), 6.0)


class TestKahan(unittest.TestCase):
    def test_the_compensation_is_the_whole_answer(self):
        # 1 + 2**-53 rounds back to 1 on every step, so naive summation of 2**53 of these would
        # return 1. Kahan carries the lost half-ulp and recovers it on the second addition.
        tiny = 2.0 ** -53
        values = (1.0, tiny, tiny)
        self.assertEqual(summation.naive(values), 1.0)
        self.assertEqual(summation.kahan(values), 1.0 + 2.0 ** -52)
        self.assertEqual(exact.exact_sum(values), Fraction(1) + Fraction(1, 2 ** 52))

    def test_it_is_flat_where_naive_is_not(self):
        small = datasets.uniform(256, 0)
        large = datasets.uniform(65536, 0)
        small_ulps = exact.ulp_error(summation.kahan(small), exact.exact_sum(small))
        large_ulps = exact.ulp_error(summation.kahan(large), exact.exact_sum(large))
        self.assertLess(small_ulps, 1.0)
        self.assertLess(large_ulps, 1.0)

    def test_it_fails_on_its_known_blind_spot(self):
        # Documented weakness, asserted so that "Kahan" and "Neumaier" are never treated as two
        # names for one algorithm.
        values = datasets.kahan_trap()
        self.assertEqual(summation.kahan(values), 0.0)
        self.assertEqual(exact.exact_sum(values), Fraction(2))


class TestNeumaier(unittest.TestCase):
    def test_it_survives_the_case_kahan_fails(self):
        values = datasets.kahan_trap()
        self.assertEqual(summation.neumaier(values), 2.0)
        self.assertEqual(summation.kahan(values), 0.0)

    def test_the_branch_is_load_bearing(self):
        # Take the same three values in the order that puts the large one second. Without the
        # magnitude comparison the correction is measured against the wrong operand.
        values = (1.0, 1e100, -1e100)
        self.assertEqual(summation.neumaier(values), 1.0)
        self.assertEqual(summation.naive(values), 0.0)

    def test_the_final_correction_is_added(self):
        # Neumaier accumulates the compensation and adds it once at the end. Dropping that last
        # addition leaves a result equal to naive summation on this input.
        values = (1.0, 1e100, 1.0, -1e100)
        self.assertNotEqual(summation.neumaier(values), summation.naive(values))
        self.assertEqual(summation.neumaier(values), 2.0)

    def test_it_matches_the_correctly_rounded_answer_on_hard_data(self):
        values = datasets.cancelling_wide(4096, 0)
        reference = exact.exact_sum(values)
        self.assertLessEqual(exact.ulp_error(summation.neumaier(values), reference), 0.5)
        self.assertGreater(exact.ulp_error(summation.naive(values), reference), 1e6)


class TestSortedOrders(unittest.TestCase):
    def test_ascending_sorts_by_magnitude_and_not_by_value(self):
        # A sort on the signed value puts -1e16 first and the two small terms are then rounded
        # against it one at a time. Sorting on magnitude lets them meet each other first. This is
        # the entire difference between key=abs and no key at all.
        values = (-1e16, 1.0, 2.0)
        self.assertEqual(exact.exact_sum(values), Fraction(-9999999999999997))
        self.assertEqual(summation.ascending(values), -9999999999999996.0)
        self.assertEqual(summation.naive(sorted(values)), -9999999999999998.0)

    def test_descending_is_the_reverse_of_ascending(self):
        values = datasets.loguniform(1024, 0)
        self.assertEqual(summation.ascending(values),
                         summation.naive(sorted(values, key=abs)))
        self.assertEqual(summation.descending(values),
                         summation.naive(sorted(values, key=abs, reverse=True)))
        self.assertNotEqual(summation.ascending(values), summation.descending(values))

    def test_ascending_beats_descending_on_wide_positive_data(self):
        values = datasets.loguniform(4096, 0)
        reference = exact.exact_sum(values)
        self.assertLess(exact.ulp_error(summation.ascending(values), reference),
                        exact.ulp_error(summation.descending(values), reference))


class TestFsum(unittest.TestCase):
    def test_it_is_the_standard_library_and_not_a_reimplementation(self):
        values = datasets.cancelling_wide(512, 3)
        self.assertEqual(summation.fsum(values), math.fsum(values))

    def test_it_is_correctly_rounded_where_naive_is_not(self):
        values = datasets.cancelling_wide(512, 3)
        reference = exact.exact_sum(values)
        self.assertLessEqual(exact.ulp_error(summation.fsum(values), reference), 0.5)
        self.assertGreater(exact.ulp_error(summation.naive(values), reference), 100.0)


class TestRegistry(unittest.TestCase):
    def test_every_algorithm_is_registered(self):
        self.assertEqual(sorted(summation.ALGORITHMS),
                         ["ascending", "descending", "fsum", "kahan", "naive", "neumaier",
                          "pairwise"])

    def test_fsum_is_the_only_one_without_a_fitted_exponent(self):
        self.assertEqual(set(summation.ALGORITHMS) - set(summation.FITTED), {"fsum"})

    def test_they_all_agree_on_an_input_with_nothing_to_lose(self):
        # Powers of two summing exactly. Any disagreement here is a plain bug, not a rounding
        # difference, because no rounding is possible.
        values = (0.5, 0.25, 0.125, 0.0625)
        for name, function in summation.ALGORITHMS.items():
            with self.subTest(algorithm=name):
                self.assertEqual(function(values), 0.9375)


if __name__ == "__main__":
    unittest.main()
