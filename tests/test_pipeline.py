"""Tests on a whole pipeline run. These are the ones that pin the published claims.

Everything here runs on the `FAST` profile, which is the same code over a smaller sweep. That is
deliberate: the assertions are about the shape of the result, and a shape that only appears at
n = 262144 would not be a shape, it would be a coincidence at one size.
"""

from __future__ import annotations

import json
import math
import unittest

from floatdrift import pipeline, summation


class PipelineCase(unittest.TestCase):
    """One FAST run shared by every test below. It takes about a fifth of a second."""

    payload: dict

    @classmethod
    def setUpClass(cls):
        cls.payload = pipeline.run(pipeline.FAST)


class TestSelfChecks(PipelineCase):
    def test_the_two_exact_paths_and_fsum_all_agree(self):
        checks = self.payload["self_checks"]
        self.assertGreater(checks["instances_checked"], 10)
        self.assertEqual(checks["fsum_disagreements"], 0)
        self.assertEqual(checks["fraction_path_disagreements"], 0)

    def test_a_negative_total_does_not_produce_a_negative_error(self):
        # Nothing in the sweep has a negative total, so this is the one instance that exercises
        # the magnitude in the relative error. An error is a distance and cannot be below zero.
        checks = self.payload["self_checks"]
        self.assertTrue(checks["negative_total_is_negative"],
                        "the instance meant to have a negative total does not, so this check "
                        "passes without testing anything")
        self.assertEqual(checks["negative_relative_errors"], 0)
        self.assertEqual(checks["negative_total_algorithms"], len(summation.ALGORITHMS))

    def test_the_platform_is_binary64(self):
        platform = self.payload["self_checks"]["platform"]
        self.assertEqual((platform["mant_dig"], platform["radix"], platform["rounds"]),
                         (53, 2, 1))

    def test_machine_epsilon_is_two_to_the_minus_fifty_two(self):
        self.assertEqual(self.payload["self_checks"]["machine_epsilon"], 2.0 ** -52)

    def test_constant_folding_did_not_rescue_anything(self):
        folding = self.payload["self_checks"]["folding"]
        self.assertTrue(folding["agree"])
        self.assertTrue(folding["cancellation_survives_folding"])


class TestGrowth(PipelineCase):
    def test_naive_grows_and_the_compensated_ones_do_not(self):
        # The central claim of the project, as an inequality between fitted exponents.
        uniform = self.payload["growth"]["uniform"]["algorithms"]
        self.assertGreater(uniform["naive"]["fit"]["exponent"], 0.3)
        self.assertLess(uniform["kahan"]["fit"]["exponent"], 0.1)
        self.assertLess(uniform["neumaier"]["fit"]["exponent"], 0.1)
        self.assertLess(uniform["pairwise"]["fit"]["exponent"], 0.1)
        self.assertGreater(uniform["naive"]["fit"]["exponent"],
                           5 * abs(uniform["neumaier"]["fit"]["exponent"]))

    def test_the_naive_fit_actually_describes_its_data(self):
        # An exponent with a low R-squared is a number, not a finding. This is the check that
        # stops "grows with n" being claimed off a fit that does not hold.
        # The threshold is loose because FAST averages three trials per size rather than nine,
        # so each point is noisier and R-squared is genuinely lower. The published profile is
        # held to a much tighter bound by scripts/build_docs.py --check, against the committed
        # measurements rather than against a run that happens to be in memory.
        fit = self.payload["growth"]["uniform"]["algorithms"]["naive"]["fit"]
        self.assertGreater(fit["r_squared"], 0.5)
        self.assertEqual(fit["skipped_zero"], 0)
        self.assertEqual(fit["points"], len(pipeline.FAST.sizes))

    def test_correlated_errors_grow_faster_than_uncorrelated_ones(self):
        # Uniform draws are all the same size, so the roundings are near enough independent and
        # the error walks up as sqrt(n). Log-uniform draws put small terms under a large running
        # total, so the roundings all push the same way and the error grows nearer to n.
        uniform = self.payload["growth"]["uniform"]["algorithms"]["naive"]["fit"]["exponent"]
        wide = self.payload["growth"]["loguniform"]["algorithms"]["naive"]["fit"]["exponent"]
        self.assertGreater(wide, uniform + 0.15)

    def test_naive_error_really_did_grow_and_not_only_fit_as_if_it_had(self):
        # The direct observation behind the fit. If these disagreed, the fit is the suspect.
        for name in ("uniform", "loguniform"):
            with self.subTest(dataset=name):
                self.assertGreater(
                    self.payload["growth"][name]["algorithms"]["naive"]["growth_ratio"], 2.0)

    def test_fsum_is_within_half_an_ulp_everywhere(self):
        for name, block in self.payload["growth"].items():
            with self.subTest(dataset=name):
                self.assertLessEqual(block["algorithms"]["fsum"]["max_ulps"], 0.5)

    def test_neumaier_is_within_half_an_ulp_everywhere_too(self):
        # Stronger than "small". Over every dataset and size in the sweep, Neumaier lands on the
        # correctly rounded answer, which is the best any single double can be.
        for name, block in self.payload["growth"].items():
            with self.subTest(dataset=name):
                self.assertLessEqual(block["algorithms"]["neumaier"]["max_ulps"], 0.5)

    def test_naive_is_not(self):
        worst = self.payload["growth"]["cancelling_wide"]["algorithms"]["naive"]["max_ulps"]
        self.assertGreater(worst, 1e5)

    def test_the_deterministic_series_run_at_one_trial(self):
        # Nine trials of 1/k would be nine identical runs reported as a spread.
        self.assertEqual(self.payload["growth"]["harmonic"]["trials"], 1)
        self.assertEqual(self.payload["growth"]["alternating"]["trials"], 1)
        self.assertEqual(self.payload["growth"]["uniform"]["trials"], pipeline.FAST.trials)

    def test_the_positive_datasets_are_perfectly_conditioned(self):
        for name in ("uniform", "loguniform", "harmonic"):
            with self.subTest(dataset=name):
                self.assertEqual(set(self.payload["growth"][name]["condition"]), {1.0})

    def test_the_cancelling_datasets_are_not(self):
        for name in ("cancelling", "cancelling_wide"):
            with self.subTest(dataset=name):
                self.assertGreater(min(self.payload["growth"][name]["condition"]), 100.0)


class TestRepresentability(PipelineCase):
    def test_the_plain_cancelling_dataset_has_a_representable_answer_every_time(self):
        # This is why fsum and Neumaier score exactly zero on it, and it is a fact about the
        # dataset rather than about the algorithms. Reported, not hidden.
        block = self.payload["growth"]["cancelling"]
        self.assertEqual(sum(block["exact_representable"]), block["instances"])

    def test_the_wide_one_never_does(self):
        block = self.payload["growth"]["cancelling_wide"]
        self.assertEqual(sum(block["exact_representable"]), 0)

    def test_and_so_the_two_report_different_things(self):
        plain = self.payload["growth"]["cancelling"]["algorithms"]["fsum"]["max_ulps"]
        wide = self.payload["growth"]["cancelling_wide"]["algorithms"]["fsum"]["max_ulps"]
        self.assertEqual(plain, 0.0)
        self.assertGreater(wide, 0.0)
        self.assertLessEqual(wide, 0.5)


class TestConditionSweep(PipelineCase):
    def test_naive_error_is_proportional_to_the_condition_number(self):
        fit = self.payload["condition"]["algorithms"]["naive"]["fit"]
        self.assertAlmostEqual(fit["exponent"], 1.0, delta=0.15)
        self.assertGreater(fit["r_squared"], 0.98)

    def test_neumaier_is_almost_indifferent_to_it(self):
        fit = self.payload["condition"]["algorithms"]["neumaier"]["fit"]
        self.assertLess(abs(fit["exponent"]), 0.2)

    def test_the_sweep_really_spans_many_orders_of_magnitude(self):
        kappas = self.payload["condition"]["condition"]
        self.assertGreater(kappas[-1] / kappas[0], 1e8)


class TestFlatten(PipelineCase):
    def test_a_float_survives_flattening_exactly(self):
        # A fingerprint built on rounded output cannot see a one-ulp sabotage, and the honest
        # looking conclusion from that is to delete the sabotage.
        lines = pipeline.flatten({"x": 0.1 + 0.2})
        self.assertEqual(lines, ["x=0.30000000000000004"])

    def test_nested_structures_get_stable_paths(self):
        lines = pipeline.flatten({"b": [1, 2], "a": {"c": True}})
        self.assertEqual(lines, ["a.c=True", "b[0]=1", "b[1]=2"])

    def test_it_is_sorted_and_therefore_order_independent(self):
        self.assertEqual(pipeline.flatten({"a": 1, "b": 2}), pipeline.flatten({"b": 2, "a": 1}))

    def test_a_nan_is_named_rather_than_repr_ed_into_a_platform_string(self):
        self.assertEqual(pipeline.flatten({"x": math.nan}), ["x=nan"])

    def test_the_run_produces_a_wide_fingerprint(self):
        # A narrow one lets a real sabotage look like a no-op.
        self.assertGreater(len(pipeline.flatten(self.payload)), 1000)


class TestPayloadShape(PipelineCase):
    def test_it_is_json_serialisable(self):
        # docs/measured.json is this object. A value that json cannot hold would be discovered
        # at publication time rather than here.
        text = json.dumps(self.payload, sort_keys=True)
        self.assertEqual(json.loads(text)["seed"], self.payload["seed"])

    def test_every_algorithm_is_measured_on_every_dataset(self):
        for name, block in self.payload["growth"].items():
            with self.subTest(dataset=name):
                self.assertEqual(sorted(block["algorithms"]), sorted(summation.ALGORITHMS))

    def test_only_fsum_goes_without_a_fitted_exponent(self):
        block = self.payload["growth"]["uniform"]["algorithms"]
        self.assertNotIn("fit", block["fsum"])
        for name in summation.FITTED:
            self.assertIn("fit", block[name])

    def test_the_profile_is_recorded_alongside_the_numbers(self):
        self.assertEqual(self.payload["profile"]["name"], "fast")
        self.assertEqual(self.payload["profile"]["sizes"], list(pipeline.FAST.sizes))
        self.assertEqual(self.payload["seed"], "floatdrift-2026-08-15")

    def test_a_profile_is_required_rather_than_a_dictionary(self):
        with self.assertRaises(TypeError) as caught:
            pipeline.run({"sizes": [1, 2]})
        self.assertIn("wants a Profile, got dict", str(caught.exception))

    def test_an_input_summing_to_zero_is_refused_with_a_reason(self):
        with self.assertRaises(ValueError) as caught:
            pipeline._measure_one((1.0, -1.0))
        self.assertIn("no relative error", str(caught.exception))


class TestHeadline(PipelineCase):
    def test_it_reads_the_payload_rather_than_restating_it(self):
        head = pipeline.headline(self.payload)
        self.assertEqual(
            head["naive_exponent_uniform"],
            self.payload["growth"]["uniform"]["algorithms"]["naive"]["fit"]["exponent"])
        self.assertEqual(head["uniform_spread_ulps"],
                         self.payload["associativity"]["spreads"][0]["spread_ulps"])

    def test_the_worst_spread_is_the_ill_conditioned_dataset(self):
        head = pipeline.headline(self.payload)
        self.assertEqual(head["worst_spread_dataset"], "cancelling_wide")
        self.assertGreater(head["worst_spread_ulps"], head["uniform_spread_ulps"] * 1000)

    def test_it_carries_no_none_where_a_number_is_expected(self):
        head = pipeline.headline(self.payload)
        for key in ("naive_exponent_uniform", "neumaier_exponent_uniform",
                    "naive_condition_exponent", "first_collapse_k"):
            with self.subTest(key=key):
                self.assertIsNotNone(head[key])


if __name__ == "__main__":
    unittest.main()
