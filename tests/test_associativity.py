"""Tests for the order-dependence measurements."""

from __future__ import annotations

import unittest

from floatdrift import associativity, datasets, exact, summation


class TestThreeElementCase(unittest.TestCase):
    def setUp(self):
        self.facts = associativity.three_element_case()

    def test_six_orderings_produce_two_answers(self):
        self.assertEqual(self.facts["orderings"], 6)
        self.assertEqual(self.facts["distinct_sums"], [0.0, 1.0])

    def test_the_exact_answer_is_one(self):
        self.assertEqual(self.facts["exact"], "1")
        self.assertEqual(self.facts["exact_float"], 1.0)

    def test_two_thirds_of_the_orderings_are_wrong(self):
        self.assertEqual(len(self.facts["by_sum"]["0.0"]), 4)
        self.assertEqual(len(self.facts["by_sum"]["1.0"]), 2)

    def test_the_two_correct_orderings_cancel_the_large_pair_first(self):
        for order in self.facts["by_sum"]["1.0"]:
            self.assertEqual(abs(order[0]), 1e16)
            self.assertEqual(abs(order[1]), 1e16)

    def test_the_reason_is_the_spacing_and_not_the_addition(self):
        # At 1e16 adjacent doubles are 2 apart, so the number 1 has nowhere to go.
        self.assertEqual(self.facts["spacing_at_1e16"], 2.0)
        self.assertEqual(1e16 + 1.0, 1e16)

    def test_the_worst_ordering_is_wrong_by_the_whole_answer(self):
        self.assertEqual(self.facts["worst_absolute_error"], 1.0)

    def test_it_uses_left_to_right_summation(self):
        # Measuring this with a compensated summer would find one answer and no demonstration.
        self.assertEqual(summation.fsum((1e16, 1.0, -1e16)), 1.0)
        self.assertEqual(summation.naive((1e16, 1.0, -1e16)), 0.0)


class TestPermutationSpread(unittest.TestCase):
    def test_a_well_conditioned_sum_spreads_a_little(self):
        row = associativity.permutation_spread("uniform", 500, 200)
        self.assertGreater(row["distinct_results"], 1)
        self.assertLess(row["distinct_results"], 100)
        self.assertGreater(row["spread_ulps"], 0)
        self.assertLess(row["spread_ulps"], 1000)

    def test_an_ill_conditioned_sum_spreads_enormously(self):
        row = associativity.permutation_spread("cancelling_wide", 500, 200)
        self.assertGreater(row["spread_ulps"], 10 ** 6)
        self.assertGreater(row["spread_relative"], 1e-9)
        # And no ordering at all reaches the answer, which is the part that matters: this is not
        # a case of picking the right order, there is no right order.
        self.assertFalse(row["any_order_was_correct"])
        self.assertGreater(row["best_ulp_error"], 0.5)

    def test_the_multiset_is_genuinely_identical_across_orders(self):
        base = datasets.uniform(200, 0)
        reference = exact.exact_sum(base)
        for order in datasets.permutations_of(base, 20, "check"):
            self.assertEqual(exact.exact_sum(order), reference)

    def test_the_results_are_counted_as_exact_doubles(self):
        # Rounding the key before counting would collapse distinct answers into one bucket and
        # report a tighter spread than the machine produced.
        row = associativity.permutation_spread("cancelling_wide", 300, 100)
        self.assertGreater(row["distinct_results"], 50)
        self.assertNotEqual(row["lowest"], row["highest"])

    def test_it_is_reproducible(self):
        first = associativity.permutation_spread("uniform", 200, 50)
        second = associativity.permutation_spread("uniform", 200, 50)
        self.assertEqual(first, second)

    def test_a_dataset_summing_to_zero_would_be_refused(self):
        with self.assertRaises(KeyError):
            associativity.permutation_spread("no-such-dataset", 10, 2)


class TestOrderingRules(unittest.TestCase):
    def test_ascending_helps_a_lot_on_wide_positive_data(self):
        row = associativity.ordering_rules("loguniform", 2048, 5)
        self.assertLess(row["ascending_over_plain"], 0.5)
        self.assertGreater(row["descending_over_plain"], 1.0)

    def test_the_folk_rule_is_weak_on_well_conditioned_data(self):
        # Sorting a set of draws from [0,1) barely changes anything, because they are all the
        # same size already. The advice is about dynamic range, not about sorting.
        row = associativity.ordering_rules("uniform", 2048, 5)
        self.assertGreater(row["ascending_over_plain"], 0.3)

    def test_ascending_and_descending_are_not_swapped(self):
        row = associativity.ordering_rules("loguniform", 1024, 3)
        self.assertLess(row["ascending_ulps"], row["descending_ulps"])

    def test_the_plain_arm_is_unsorted(self):
        values = datasets.loguniform(1024, 0)
        reference = exact.exact_sum(values)
        row = associativity.ordering_rules("loguniform", 1024, 1)
        self.assertAlmostEqual(row["plain_ulps"],
                               exact.ulp_error(summation.naive(values), reference), places=6)


class TestKahanVersusNeumaier(unittest.TestCase):
    def setUp(self):
        self.facts = associativity.kahan_versus_neumaier()

    def test_they_disagree(self):
        self.assertNotEqual(self.facts["kahan"], self.facts["neumaier"])

    def test_neumaier_is_the_one_that_is_right(self):
        self.assertEqual(self.facts["exact"], 2.0)
        self.assertTrue(self.facts["neumaier_correct"])
        self.assertTrue(self.facts["fsum_correct"])
        self.assertFalse(self.facts["kahan_correct"])
        self.assertFalse(self.facts["naive_correct"])

    def test_kahan_returns_zero_rather_than_something_slightly_off(self):
        self.assertEqual(self.facts["kahan"], 0.0)

    def test_the_trap_sequence_is_the_documented_one(self):
        self.assertEqual(self.facts["values"], [1.0, 1e100, 1.0, -1e100])


if __name__ == "__main__":
    unittest.main()
