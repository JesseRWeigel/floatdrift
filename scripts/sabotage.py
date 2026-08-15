#!/usr/bin/env python3
"""Break floatdrift on purpose and require the suite to notice.

A green suite proves nothing on its own. It has to be shown failing on a tree that is really
wrong, or "all green" only means "nothing ran".

Three gates, and a sabotage scores only if it clears all three.

  1. It APPLIES. The edit changed the file. A patch whose target text has drifted does nothing,
     and a suite that passes against an unmodified tree looks like a suite that caught something.
  2. It MOVES THE MEASUREMENT. `scripts/measure.py` prints a different fingerprint.
  3. Only then, it is CAUGHT. The unit suite fails.

Gate 2 has three shapes, because there are three ways a breakage can show, and collapsing them
would either score a real catch as a failure or let a no-op through as a catch.

  attack   the tool still runs and now reports a different number. Fingerprint MUST move.
  dormant  a guard that finds nothing wrong when the input is correct. Disabling it cannot
           change the output, so the requirement is inverted and stricter: fingerprint UNCHANGED
           and the suite fails anyway. A "guard" whose removal moves the output was never
           dormant, and it is rerun as a plain attack.
  loud     the breakage stops the tool rather than corrupting it: a guard fires, or the code
           divides by zero or recurses forever. There is no wrong number to compare because
           there is no number. `scripts/measure.py` MUST exit nonzero, and the suite must still
           fail. A "loud" sabotage that produces a fingerprint anyway was not loud, and it is
           rerun as a plain attack.

The distinction matters for reading the score. A loud catch says the failure mode is a crash,
which is the cheap kind. An attack catch says the tool would have carried on and published a
wrong number, and only the suite stood between that and the page.

The null control runs first. An unmodified copy of the tree, in a directory with a different name
and a different path length, must fingerprint identically. If it does not, the measurement tracks
the working directory, gate 2 is free for every sabotage below, and the run proves nothing.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP = {".git", ".venv", "__pycache__", "docs"}
RUN_TIMEOUT = 600

# (name, file, find, replace, mode)
SABOTAGES = [
    # ------------------------------------------------------------ the algorithms themselves
    ("naive summation quietly calls the correctly rounded fsum",
     "floatdrift/summation.py",
     "    total = 0.0\n    for value in values:\n        total += value\n    return total",
     "    import math\n    return math.fsum(values)", "attack"),
    ("kahan keeps no compensation, so it is naive summation with extra steps",
     "floatdrift/summation.py",
     "        compensation = (candidate - total) - adjusted",
     "        compensation = 0.0", "attack"),
    ("kahan never applies the compensation it computed",
     "floatdrift/summation.py",
     "        adjusted = value - compensation",
     "        adjusted = value", "attack"),
    ("neumaier loses the magnitude branch that is the whole difference from kahan",
     "floatdrift/summation.py",
     "        if abs(total) >= abs(value):",
     "        if True:", "attack"),
    ("neumaier never adds its accumulated correction back",
     "floatdrift/summation.py",
     "    return total + compensation",
     "    return total", "attack"),
    ("pairwise splits off one element at a time, which is a chain and not a tree",
     "floatdrift/summation.py",
     "    middle = count // 2",
     "    middle = 1", "loud"),
    ("the pairwise block size is unbounded, so it never recurses",
     "floatdrift/summation.py",
     "    if count <= block:",
     "    if count <= 10 ** 9:", "attack"),
    ("ascending sorts by signed value rather than by magnitude",
     "floatdrift/summation.py",
     "    return naive(sorted(values, key=abs))",
     "    return naive(sorted(values))", "attack"),
    ("descending is not reversed, so both sorted arms are the same arm",
     "floatdrift/summation.py",
     "    return naive(sorted(values, key=abs, reverse=True))",
     "    return naive(sorted(values, key=abs))", "attack"),

    # ------------------------------------------------------------ the exact reference
    ("the exact reference is rounded to a double before anything is measured against it",
     "floatdrift/exact.py",
     "    return Fraction(total, denominator)",
     "    return Fraction(float(Fraction(total, denominator)))", "attack"),
    ("the common denominator is never widened, so every fraction truncates to an integer",
     "floatdrift/exact.py",
     "        if den > denominator:",
     "        if False:", "loud"),
    ("relative error is divided by the signed reference, so half the errors are negative",
     "floatdrift/exact.py",
     "    return float(absolute_error(approx, reference) / abs(reference))",
     "    return float(absolute_error(approx, reference) / reference)", "attack"),
    ("ulp error is not scaled by the gap at the answer, so it is an absolute error",
     "floatdrift/exact.py",
     "    step = math.ulp(nearest) if nearest != 0 else math.ulp(0.0)",
     "    step = 1.0", "attack"),
    ("the condition number drops the absolute values, so everything looks well conditioned",
     "floatdrift/exact.py",
     "        magnitude += abs(Fraction(value))",
     "        magnitude += Fraction(value)", "attack"),
    ("the fsum cross check accepts anything within a tolerance instead of the exact bits",
     "floatdrift/exact.py",
     "    return bits.bits(got) == bits.bits(rounded), got, rounded",
     "    return abs(got - rounded) < 1e-9, got, rounded", "dormant"),
    ("a non-finite result is measured instead of refused",
     "floatdrift/exact.py",
     "    if math.isnan(approx) or math.isinf(approx):",
     "    if False:", "dormant"),

    # ------------------------------------------------------------ the bit level view
    ("the bit pattern is read with mismatched byte order",
     "floatdrift/bits.py",
     '    return struct.unpack(">Q", struct.pack(">d", value))[0]',
     '    return struct.unpack(">Q", struct.pack("<d", value))[0]', "loud"),
    ("a mantissa of all zeros is reported as carrying every bit",
     "floatdrift/bits.py",
     "    if mantissa == 0:\n        return MANTISSA_BITS",
     "    if mantissa == 0:\n        return 0", "attack"),
    ("negative doubles are not mapped onto the ordered line, so ulp distances are nonsense",
     "floatdrift/bits.py",
     "    if raw & SIGN_BIT:\n        return -(raw & ~SIGN_BIT)",
     "    if raw & SIGN_BIT:\n        return raw", "attack"),
    ("correct digits are counted from the absolute error rather than the relative one",
     "floatdrift/bits.py",
     "    ratio = difference / abs(reference)",
     "    ratio = difference", "attack"),
    ("the platform guard never raises, so a machine with 40 bit floats would be measured",
     "floatdrift/bits.py",
     "    if problems:\n        raise RuntimeError(",
     "    if False:\n        raise RuntimeError(", "dormant"),

    # ------------------------------------------------------------ the seeded inputs
    ("the trial is dropped from the seed, so nine trials are one trial nine times",
     "floatdrift/datasets.py",
     'return random.Random(f"{BASE_SEED}|{name}|{n}|{trial}")',
     'return random.Random(f"{BASE_SEED}|{name}|{n}")', "attack"),
    ("the size is dropped from the seed, so every sweep is nested prefixes of one draw",
     "floatdrift/datasets.py",
     'return random.Random(f"{BASE_SEED}|{name}|{n}|{trial}")',
     'return random.Random(f"{BASE_SEED}|{name}|{trial}")', "attack"),
    ("the wide cancelling dataset loses its dynamic range and becomes the narrow one",
     "floatdrift/datasets.py",
     "head = [rng.uniform(-1.0, 1.0) * (10.0 ** rng.uniform(-14, 2)) for _ in range(n - 1)]",
     "head = [rng.uniform(-1.0, 1.0) for _ in range(n - 1)]", "attack"),
    ("the permutations are not shuffled, so every ordering is the same ordering",
     "floatdrift/datasets.py",
     "        rng.shuffle(shuffled)",
     "        pass", "attack"),
    ("the kahan trap sequence no longer triggers the case it exists for",
     "floatdrift/datasets.py",
     "    return (1.0, 1e100, 1.0, -1e100)",
     "    return (1.0, 1.0, 1.0, 1.0)", "attack"),
    ("an unknown dataset name is accepted rather than named in an error",
     "floatdrift/datasets.py",
     "    if name not in DATASETS:",
     "    if False:", "dormant"),

    # ------------------------------------------------------------ the fit
    ("the slope is divided by the point count instead of the variance in x",
     "floatdrift/growth.py",
     "    exponent = covariance / variance",
     "    exponent = covariance / count", "attack"),
    ("zero errors are floored instead of dropped, so the floor sets the exponent",
     "floatdrift/growth.py",
     "        if error <= 0.0:\n            skipped += 1\n            continue",
     "        if error <= 0.0:\n            error = 1e-300", "attack"),
    ("the root is dropped from root mean square",
     "floatdrift/growth.py",
     "    return math.sqrt(total / len(values))",
     "    return total / len(values)", "attack"),
    ("R-squared is reported as 1 whatever the residuals are",
     "floatdrift/growth.py",
     "    r_squared = 1.0 - residual_sum / total_sum if total_sum > 0 else 0.0",
     "    r_squared = 1.0", "attack"),
    ("the growth ratio is inverted",
     "floatdrift/growth.py",
     "    return errors[-1] / errors[0]",
     "    return errors[0] / errors[-1]", "attack"),
    ("a non-finite error is fitted rather than refused",
     "floatdrift/growth.py",
     "        if not math.isfinite(error):",
     "        if False:", "dormant"),

    # ------------------------------------------------------------ cancellation
    ("the stable quadratic form subtracts, which is the cancellation it exists to avoid",
     "floatdrift/cancellation.py",
     "    q = -0.5 * (b + math.copysign(root, b))",
     "    q = -0.5 * (b - math.copysign(root, b))", "loud"),
    ("the naive quadratic form takes the other root, so it never cancels",
     "floatdrift/cancellation.py",
     "    return (-b + math.sqrt(b * b - 4.0 * a * c)) / (2.0 * a)",
     "    return (-b - math.sqrt(b * b - 4.0 * a * c)) / (2.0 * a)", "attack"),
    ("the high precision reference is computed at double precision",
     "floatdrift/cancellation.py",
     "        context.prec = REFERENCE_DIGITS",
     "        context.prec = 16", "attack"),
    ("(1+x)-1 is graded against the double for x rather than against the decimal x",
     "floatdrift/cancellation.py",
     "        truth = Fraction(10) ** -k",
     "        truth = Fraction(x)", "attack"),
    ("the discriminant collapse test is inverted, so it reports the first b it tries",
     "floatdrift/cancellation.py",
     "        if b * b - 4.0 * a * c == b * b and b * b != math.inf:",
     "        if b * b - 4.0 * a * c != b * b and b * b != math.inf:", "attack"),

    # ------------------------------------------------------------ order dependence
    ("the ordering demonstration uses a compensated summer, so every order agrees",
     "floatdrift/associativity.py",
     "        total = summation.naive(order)",
     "        total = summation.fsum(order)", "attack"),
    ("permutation results are rounded before being counted as distinct",
     "floatdrift/associativity.py",
     "        total = summer(order)\n        results[total] = results.get(total, 0) + 1",
     "        total = round(summer(order), 9)\n        results[total] = results.get(total, 0) + 1",
     "attack"),
    ("whether any ordering reached the right answer is asserted rather than checked",
     "floatdrift/associativity.py",
     '        "any_order_was_correct": nearest in results,',
     '        "any_order_was_correct": True,', "attack"),
    ("ascending and descending are swapped in the ordering comparison",
     "floatdrift/associativity.py",
     "        ascending_errors.append(exact.ulp_error(summation.ascending(values), reference))",
     "        ascending_errors.append(exact.ulp_error(summation.descending(values), reference))",
     "attack"),

    # ------------------------------------------------------------ the pipeline
    ("representability is asserted rather than measured, so the two datasets look alike",
     "floatdrift/pipeline.py",
     '        "exact_representable": Fraction(exact.to_nearest_double(reference)) == reference,',
     '        "exact_representable": True,', "attack"),
    ("the deterministic series are run for many trials, averaging identical numbers",
     "floatdrift/pipeline.py",
     "        trials = profile.trials if seeded else 1",
     "        trials = profile.trials", "attack"),
    ("floats are rounded on the way into the fingerprint, hiding any small change",
     "floatdrift/pipeline.py",
     '            lines.append(f"{prefix}={payload!r}")',
     '            lines.append(f"{prefix}={payload:.6g}")', "attack"),
    ("an input summing to exactly zero is measured instead of refused",
     "floatdrift/pipeline.py",
     "    if reference == 0:\n        raise ValueError(\"an input summing to exactly zero",
     "    if False:\n        raise ValueError(\"an input summing to exactly zero", "dormant"),
    ("a plain dictionary is accepted where a Profile is required",
     "floatdrift/pipeline.py",
     "    if not isinstance(profile, Profile):",
     "    if False:", "dormant"),
]


def copy_tree(destination: str) -> None:
    os.makedirs(destination, exist_ok=True)
    for name in os.listdir(ROOT):
        if name in SKIP:
            continue
        source = os.path.join(ROOT, name)
        target = os.path.join(destination, name)
        if os.path.isdir(source):
            shutil.copytree(source, target, ignore=shutil.ignore_patterns(*SKIP))
        else:
            shutil.copy2(source, target)


def run(tree: str, args: list[str]):
    try:
        return subprocess.run(
            [sys.executable, *args], cwd=tree, capture_output=True, text=True,
            timeout=RUN_TIMEOUT,
            env={**os.environ, "PYTHONPATH": tree, "PYTHONDONTWRITEBYTECODE": "1"})
    except subprocess.TimeoutExpired:
        return None


def fingerprint(tree: str) -> tuple[int | None, str | None]:
    """(exit code, fingerprint). A None exit code means the run timed out rather than finished.

    Both halves are returned because a sabotage that stops the tool and one that makes it lie are
    caught in different ways, and a harness that only looked at the fingerprint would score the
    first as "changed nothing measurable" and send you off to weaken a check that was fine.
    """
    out = run(tree, ["scripts/measure.py"])
    if out is None:
        return None, None
    for line in out.stdout.splitlines():
        if line.startswith("FINGERPRINT "):
            return out.returncode, line.split(" ", 1)[1].strip()
    return out.returncode, None


def tests_pass(tree: str) -> bool:
    out = run(tree, ["-m", "unittest", "discover", "-s", "tests", "-t", ".", "-f"])
    return out is not None and out.returncode == 0


def main() -> int:
    duplicates = [name for name, _, _, _, _ in SABOTAGES
                  if sum(1 for other, *_ in SABOTAGES if other == name) > 1]
    if duplicates:
        print(f"FAIL two sabotages share a name, so one of them cannot be reported: "
              f"{sorted(set(duplicates))}")
        return 1
    unknown = sorted({mode for *_, mode in SABOTAGES} - {"attack", "dormant", "loud"})
    if unknown:
        print(f"FAIL unknown sabotage mode(s) {unknown}; a mode the scoring loop does not "
              f"handle would be scored by whichever branch happened to catch it")
        return 1

    workspace = tempfile.mkdtemp(prefix="floatdrift-sabotage-")
    try:
        baseline_tree = os.path.join(workspace, "baseline")
        copy_tree(baseline_tree)
        baseline_code, baseline = fingerprint(baseline_tree)
        if baseline is None or baseline_code != 0:
            print("FAIL the baseline tree produced no fingerprint at all")
            return 1

        control_tree = os.path.join(workspace, "a-differently-named-copy-of-the-same-tree")
        copy_tree(control_tree)
        _, control = fingerprint(control_tree)
        if control != baseline:
            print("FAIL null control: an unmodified copy fingerprinted differently.")
            print(f"     baseline {baseline}\n     control  {control}")
            print("     The measurement tracks the working directory, so gate 2 would be free")
            print("     for every sabotage below. Not scoring this run.")
            return 1
        print(f"null control: an unmodified copy fingerprints identically ({baseline[:16]})")

        if not tests_pass(baseline_tree):
            print("FAIL the suite does not pass on an unsabotaged tree, so a failure below "
                  "would mean nothing")
            return 1
        print("baseline: the suite passes before anything is broken\n")

        caught = 0
        failures: list[str] = []
        for index, (name, relative, find, replace, mode) in enumerate(SABOTAGES):
            tree = os.path.join(workspace, f"s{index:02d}")
            copy_tree(tree)
            path = os.path.join(tree, relative)
            with open(path, encoding="utf-8") as handle:
                original = handle.read()
            if find not in original:
                failures.append(f"{name}: DID NOT APPLY, the target text is not in {relative}")
                print(f"  gate 1 FAIL  {name}")
                continue
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(original.replace(find, replace, 1))

            code, moved = fingerprint(tree)
            if code is None:
                failures.append(f"{name}: scripts/measure.py timed out after {RUN_TIMEOUT}s, so "
                                f"gate 2 could not be judged either way")
                print(f"  gate 2 FAIL  {name} (timed out)")
                continue
            if mode == "loud":
                if code == 0:
                    failures.append(
                        f"{name}: filed as loud, but measure.py exited 0 and produced a "
                        f"fingerprint, so the tool carried on. Rerun it as a plain attack.")
                    print(f"  gate 2 FAIL  {name} (filed loud, ran fine)")
                    continue
            elif mode == "dormant":
                if moved is None:
                    failures.append(f"{name}: filed as dormant, but the tree stopped producing a "
                                    f"fingerprint, so it is loud rather than dormant")
                    print(f"  gate 2 FAIL  {name} (filed dormant, stopped the tool)")
                    continue
                if moved != baseline:
                    failures.append(
                        f"{name}: expected dormant code, but the measurement moved. It was "
                        f"doing something visible, so rerun it as a plain attack instead.")
                    print(f"  gate 2 FAIL  {name} (dormant code changed the output)")
                    continue
            else:
                if moved is None:
                    failures.append(
                        f"{name}: the tree stopped producing a fingerprint at all (exit {code}). "
                        f"That is a catch, but a different one; file it as loud.")
                    print(f"  gate 2 FAIL  {name} (no output to compare)")
                    continue
                if moved == baseline:
                    failures.append(
                        f"{name}: APPLIED but changed nothing measurable. Either the sweep never "
                        f"exercises this path or the fingerprint cannot see it.")
                    print(f"  gate 2 FAIL  {name} (output unchanged)")
                    continue

            if tests_pass(tree):
                failures.append(f"{name}: NOT CAUGHT, the suite passed on a broken tree")
                print(f"  gate 3 FAIL  {name}")
                continue

            caught += 1
            shape = {"attack": "output moved", "dormant": "dormant",
                     "loud": f"stopped the tool, exit {code}"}[mode]
            print(f"  caught       {name} ({shape})")

        print()
        total = len(SABOTAGES)
        tally = {mode: sum(1 for sabotage in SABOTAGES if sabotage[4] == mode)
                 for mode in ("attack", "dormant", "loud")}
        print(f"{caught} of {total} sabotages caught "
              f"({tally['attack']} moved the measurement, {tally['dormant']} dormant, "
              f"{tally['loud']} stopped the tool)")
        for message in failures:
            print(f"  FAIL {message}")
        if failures:
            print("SABOTAGE SUITE FAILED")
            return 1
        print("SABOTAGE SUITE PASSED")
        return 0
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
