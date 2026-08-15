"""`python3 -m floatdrift`. Prints the measurements as text or as JSON.

Deliberately thin. Everything it prints comes out of `pipeline.run`, so the command line cannot
show a number the published page does not have and the page cannot show one the command line
cannot reproduce.
"""

from __future__ import annotations

import argparse
import json
import sys

from . import pipeline, summation


def _fmt(value: float, digits: int = 3) -> str:
    if value == 0:
        return "0"
    return f"{value:.{digits}e}"


def render_text(payload: dict) -> str:
    head = pipeline.headline(payload)
    lines = [
        f"floatdrift, profile {payload['profile']['name']}, seed {payload['seed']}",
        "",
        "error against n, fitted as log10(relative error) = c + p*log10(n)",
    ]
    for name, block in payload["growth"].items():
        lines.append(f"  {name}  ({block['description']}, {block['trials']} trial(s) per size, "
                     f"n = {block['sizes'][0]}..{block['sizes'][-1]})")
        for algorithm in summation.ALGORITHMS:
            record = block["algorithms"][algorithm]
            fit = record.get("fit")
            if fit is None:
                shape = "not fitted"
            elif fit.get("exponent") is None:
                shape = f"no fit: {fit['reason']}"
            else:
                shape = f"p={fit['exponent']:+.4f}  R2={fit['r_squared']:.4f}"
            lines.append(f"    {algorithm:<11} {shape:<26} "
                         f"err {_fmt(record['relative'][0])} -> {_fmt(record['relative'][-1])}  "
                         f"worst {record['max_ulps']:.3g} ulp  "
                         f"bit-exact {record['bit_exact_cells']}/{record['cells']}")
        lines.append("")

    condition = payload["condition"]
    lines.append(f"error against the condition number, n fixed at {condition['n']}, "
                 f"kappa {_fmt(condition['condition'][0])} -> {_fmt(condition['condition'][-1])}")
    for algorithm in summation.ALGORITHMS:
        record = condition["algorithms"][algorithm]
        fit = record.get("fit")
        if fit is None:
            shape = "not fitted"
        elif fit.get("exponent") is None:
            shape = f"no fit: {fit['reason']}"
        else:
            shape = f"p={fit['exponent']:+.4f}  R2={fit['r_squared']:.4f}"
        lines.append(f"    {algorithm:<11} {shape:<26} "
                     f"err {_fmt(record['relative'][0])} -> {_fmt(record['relative'][-1])}")

    lines += ["", "catastrophic cancellation"]
    for row in payload["cancellation"]["one_plus_x"]:
        lines.append(f"    (1 + 1e-{row['k']:02d}) - 1 = {row['computed']!r:<24} "
                     f"{row['correct_digits']:5.2f} correct digits, "
                     f"{row['trailing_zero_bits']} of 52 mantissa bits are zero")
    lines.append("")
    for row in payload["cancellation"]["quadratic"]:
        lines.append(f"    x^2 + 1e{row['k']:02d} x + 1: naive {row['naive_digits']:5.2f} digits, "
                     f"stable {row['stable_digits']:5.2f} digits"
                     f"{'   [discriminant collapsed]' if row['discriminant_collapsed'] else ''}")
    collapse = payload["cancellation"]["collapse"]
    lines.append(f"    4ac falls under half an ulp of b*b at b = {collapse['b']!r} "
                 f"(ulp {collapse['ulp_of_b_squared']!r})")

    classic = payload["cancellation"]["classic"]
    lines += ["", "0.1 + 0.2",
              f"    0.1 is exactly {classic['a_exact']}",
              f"    0.2 is exactly {classic['b_exact']}",
              f"    the sum is exactly {classic['sum_exact']}",
              f"    0.3 is exactly {classic['c_exact']}",
              f"    they are {classic['ulps_apart']} representable step(s) apart"]

    assoc = payload["associativity"]
    three = assoc["three_element"]
    lines += ["", "order dependence",
              f"    {three['values']} in all {three['orderings']} orders gives "
              f"{three['distinct_sums']}, exact answer {three['exact']}"]
    for row in assoc["spreads"]:
        lines.append(f"    {row['dataset']} n={row['n']}: {row['orders']} orders gave "
                     f"{row['distinct_results']} distinct doubles, {row['spread_ulps']} ulp "
                     f"apart, correctly rounded answer reached: {row['any_order_was_correct']}")
    for row in assoc["ordering"]:
        lines.append(f"    {row['dataset']} n={row['n']}: sorting ascending scores "
                     f"{row['ascending_over_plain']:.3f} of the unsorted error, "
                     f"descending {row['descending_over_plain']:.3f}")
    trap = assoc["kahan_vs_neumaier"]
    lines.append(f"    {trap['values']}: kahan {trap['kahan']!r}, neumaier {trap['neumaier']!r}, "
                 f"exact {trap['exact']!r}")

    checks = payload["self_checks"]
    lines += ["", "self checks",
              f"    {checks['instances_checked']} inputs: "
              f"{checks['fsum_disagreements']} disagreements with math.fsum, "
              f"{checks['fraction_path_disagreements']} between the two exact paths",
              f"    significand {checks['platform']['mant_dig']} bits, "
              f"radix {checks['platform']['radix']}, rounding mode "
              f"{checks['platform']['rounds']}, constant folding faithful: "
              f"{checks['folding']['agree']}",
              "",
              f"headline: naive grows as n^{head['naive_exponent_uniform']:.3f} on well "
              f"conditioned data and n^{head['naive_exponent_loguniform']:.3f} on wide data; "
              f"neumaier as n^{head['neumaier_exponent_uniform']:.3f}"]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="floatdrift", description=__doc__.splitlines()[0])
    parser.add_argument("--profile", default="published", choices=sorted(pipeline.PROFILES),
                        help="published is the full sweep; fast is the same measurements small")
    parser.add_argument("--json", action="store_true", help="emit the whole payload as JSON")
    args = parser.parse_args(argv)

    payload = pipeline.run(pipeline.PROFILES[args.profile])
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(render_text(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
