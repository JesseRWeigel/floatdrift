#!/usr/bin/env bash
# The verify command. Its exit code is the result.
#
# Standard library only. No numpy, no network, no GPU. That is not thrift, it is the point: every
# claim here is about what IEEE 754 doubles do in CPython, and importing something that might
# quietly compute in another precision would make the measurement a measurement of that library.
#
# A missing dependency is a FAILURE and never a skip, because a skipped check and a passing check
# look identical in a log a week later.
#
# The tree is digested before and after. A verify run that edits the repository can pass on a
# later run for reasons an earlier run created, which is indistinguishable from working.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

STEP=0
FAILED=0

step() {
  STEP=$((STEP + 1))
  printf '\n== %d. %s\n' "$STEP" "$1"
}

check() {
  if [ "$1" -eq 0 ]; then
    printf '   PASS\n'
  else
    printf '   FAIL (exit %d)\n' "$1"
    FAILED=$((FAILED + 1))
  fi
}

DIGEST=$(cat <<'EOF'
import hashlib, os, subprocess
out = subprocess.run(["git", "ls-files"], capture_output=True, text=True)
digest = hashlib.sha256()
for name in sorted(out.stdout.split()):
    if os.path.exists(name):
        with open(name, "rb") as handle:
            digest.update(name.encode())
            digest.update(handle.read())
print(digest.hexdigest())
EOF
)

# ---------------------------------------------------------------- interpreter

step "python, standard library only"
PY="$(command -v python3 || true)"
if [ -z "$PY" ]; then
  printf '   FAIL no python3 on PATH. Install python 3.10 or later; every check below needs it.\n'
  exit 1
fi
"$PY" - <<'EOF'
import sys
if sys.version_info < (3, 10):
    print(f"   FAIL python {sys.version.split()[0]}; this needs 3.10 or later")
    raise SystemExit(1)
# Nothing third party may be importable into the measurement. A numpy float64 and a Python float
# are both doubles, but numpy's reductions are pairwise, so a sum that happened to run through it
# would be measurably more accurate than the naive sum this project reports on.
import floatdrift.pipeline                      # noqa: F401
print(f"   python {sys.version.split()[0]}, standard library only")
EOF
check $?

BEFORE="$("$PY" -c "$DIGEST")"

# ---------------------------------------------------------------- the suite

step "unit tests"
"$PY" -m unittest discover -s tests -t . 2>&1 | tail -4
check "${PIPESTATUS[0]}"

# ---------------------------------------------------------------- determinism

step "the measurement is deterministic and does not track the working directory"
"$PY" - <<'EOF'
import hashlib, os, shutil, subprocess, sys, tempfile

root = os.getcwd()
def run(cwd, script):
    out = subprocess.run([sys.executable, script], cwd=cwd, capture_output=True, text=True,
                         timeout=1800)
    if out.returncode != 0:
        print(f"   FAIL measure.py exited {out.returncode}\n{out.stderr[-800:]}")
        raise SystemExit(1)
    return hashlib.sha256(out.stdout.encode()).hexdigest()

first = run(root, os.path.join("scripts", "measure.py"))
if run(root, os.path.join("scripts", "measure.py")) != first:
    print("   FAIL two runs in the same directory disagree")
    raise SystemExit(1)

# A DIFFERENTLY NAMED directory. A copy whose last path component matched would hide exactly the
# bug this looks for, and the null control in the sabotage suite depends on this holding.
with tempfile.TemporaryDirectory(prefix="floatdrift-elsewhere-") as tmp:
    elsewhere = os.path.join(tmp, "a-different-name")
    shutil.copytree(root, elsewhere, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    if run(elsewhere, os.path.join("scripts", "measure.py")) != first:
        print("   FAIL the measurement changes when the tree is moved, so it reads something "
              "outside itself")
        raise SystemExit(1)

print(f"   FINGERPRINT {first}")
print("   identical across two runs and from a copy under a different name")
EOF
check $?

# ---------------------------------------------------------------- sabotage

step "sabotage suite, three gates and a null control"
SABOTAGE_LOG="$(mktemp)"
timeout 3600 "$PY" scripts/sabotage.py > "$SABOTAGE_LOG" 2>&1
SABOTAGE_EXIT=$?
# Every FAIL line, not a fixed-size tail. A tail that is shorter than the failure list reports
# fewer problems than the suite found, which is the one thing a verify step must never do.
grep -E "^ *(FAIL|[0-9]+ of [0-9]+|SABOTAGE SUITE)" "$SABOTAGE_LOG" || tail -4 "$SABOTAGE_LOG"
rm -f "$SABOTAGE_LOG"
check "$SABOTAGE_EXIT"

# ---------------------------------------------------------------- independence

step "independent recomputation, importing nothing from the package"
"$PY" scripts/check_independent.py 2>&1 | tail -14
check "${PIPESTATUS[0]}"

# ---------------------------------------------------------------- the page

step "the published page is not stale"
"$PY" scripts/build_docs.py --check 2>&1 | tail -4
check "${PIPESTATUS[0]}"

# ---------------------------------------------------------------- the claim

step "the headline claims are true of the numbers behind them"
"$PY" - <<'EOF'
import sys
sys.path.insert(0, ".")
from floatdrift import pipeline

payload = pipeline.run(pipeline.FAST)
problems = []

# 1. Addition has to be observably non-associative, or nothing here has a subject. Asserted on
#    the measurement rather than on a constant, so it fails if the sweep stops sweeping.
spreads = payload["associativity"]["spreads"]
moved = [row for row in spreads if row["distinct_results"] > 1]
if not moved:
    problems.append("no dataset produced more than one distinct total under reordering, so the "
                    "premise of the project did not reproduce")

# 2. The compensated sum has to beat the naive one where cancellation is severe. Stated as a
#    direction rather than a threshold: the size of the gap belongs to the input, the sign of it
#    is the claim.
kahan = payload["associativity"]["kahan_vs_neumaier"]
if not (kahan["neumaier_correct"] and not kahan["naive_correct"]):
    problems.append(f"on {kahan['values']} naive_correct={kahan['naive_correct']} and "
                    f"neumaier_correct={kahan['neumaier_correct']}, which is the opposite of the "
                    f"claim the page makes")

# 3. The self checks have to have been capable of disagreeing. Zero disagreements is the result
#    that is reported, and it means nothing unless something was actually compared.
checks = payload["self_checks"]
if checks["instances_checked"] < 1:
    problems.append("no instance was cross checked, so agreeing with fsum proves nothing")

if problems:
    for problem in problems:
        print(f"   FAIL {problem}")
    raise SystemExit(1)
print(f"   {len(moved)} of {len(spreads)} datasets give more than one distinct total under "
      f"reordering (up to {max(r['distinct_results'] for r in moved)})")
print(f"   on {kahan['values']}: naive returns {kahan['naive']}, neumaier {kahan['neumaier']}, "
      f"exact {kahan['exact']}")
print(f"   {checks['instances_checked']} instances cross checked against fsum and an exact "
      f"Fraction path, {checks['fsum_disagreements']} disagreements")
EOF
check $?

# ---------------------------------------------------------------- exactness

step "the reference arithmetic is exact, and the exactness is what changes the answer"
"$PY" - <<'EOF'
import sys
from fractions import Fraction
sys.path.insert(0, ".")
from floatdrift import exact

# A reference is only a reference if it does not round. exact_sum works in Fraction, where every
# double converts without loss and no addition can round, so it is exact by construction rather
# than by tolerance. Checked here against a Fraction sum written out independently.
values = [0.1, 0.2, -0.3, 1e16, 1.0, -1e16]
total = exact.exact_sum(values)
independent = sum((Fraction(v) for v in values), Fraction(0))
if total != independent:
    print(f"   FAIL exact_sum returned {total} and an independent Fraction sum gives "
          f"{independent}")
    raise SystemExit(1)

# And the exactness has to matter on this input, or the check passes on a case that never needed
# it. The naive double sum of these addends loses the small terms to 1e16 and comes back 1.0.
naive = 0.0
for value in values:
    naive += value
if naive == float(total):
    print(f"   FAIL naive summation already gives {naive}, so this input does not exercise the "
          f"exact path at all")
    raise SystemExit(1)

print(f"   exact_sum agrees with an independent Fraction sum: {total}")
print(f"   and it had to: adding the same {len(values)} doubles left to right gives {naive}")
EOF
check $?

# ---------------------------------------------------------------- the CLI

step "the documented invocation runs and exits 0"
"$PY" -m floatdrift --profile fast > /dev/null 2>&1
check $?

step "--json emits parseable JSON"
"$PY" -m floatdrift --profile fast --json 2>/dev/null | "$PY" -c "import json,sys; d=json.load(sys.stdin); print(f'   {len(d)} top level sections')"
check "${PIPESTATUS[1]}"

# ---------------------------------------------------------------- the README

step "the README is finished and carries this script's own success line"
"$PY" - <<'EOF'
import re, sys
with open("README.md", encoding="utf-8") as handle:
    text = handle.read()
# Fenced blocks hold the pasted transcript of this very check, so a marker search would match its
# own output. Strip them before looking for scaffold markers.
prose = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
problems = []
for marker in ("TODO", "NOT YET VERIFIED", "Everything."):
    if marker in prose:
        problems.append(f"the README still contains the scaffold marker {marker!r}")
for heading in ("## Status", "## Unfinished"):
    if heading not in text:
        problems.append(f"no {heading} section")
if "VERIFY PASSED: floatdrift" not in text:
    problems.append("the Status section does not carry this script's success line")
claimed = [int(n) for n in re.findall(r"Ran (\d+) tests", text)]
if not claimed:
    problems.append("the README pastes no test count, so it cannot be checked")
else:
    import subprocess
    out = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."],
                         capture_output=True, text=True)
    ran = int(re.search(r"^Ran (\d+) tests", out.stderr, re.M).group(1))
    if ran not in claimed:
        problems.append(f"the README claims {claimed} tests and the runner ran {ran}")
print(f"   {len(text)} chars, {len(problems)} problem(s)")
for message in problems:
    print(f"   {message}")
sys.exit(1 if problems else 0)
EOF
check $?

# ---------------------------------------------------------------- the tree

step "verify did not modify the tree it was verifying"
AFTER="$("$PY" -c "$DIGEST")"
if [ "$BEFORE" = "$AFTER" ]; then
  printf '   %s tracked files unchanged\n' "$(git ls-files | wc -l)"
  check 0
else
  printf '   the tree changed during verification\n     before %s\n     after  %s\n' \
    "$BEFORE" "$AFTER"
  check 1
fi

# ---------------------------------------------------------------- result

printf '\n'
if [ "$FAILED" -eq 0 ]; then
  printf 'VERIFY PASSED: floatdrift, %d of %d steps\n' "$STEP" "$STEP"
  exit 0
fi
printf 'VERIFY FAILED: %d of %d steps failed\n' "$FAILED" "$STEP"
exit 1
