# floatdrift

How floating point summation error actually grows with the number of addends, measured rather
than quoted, with the exact answer computed in `Fraction` so "error" means the real thing.

Catalog task: `EDU-002`. One of a public catalog of build ideas:
https://github.com/JesseRWeigel/722-things-to-build

**[The curves, the fits, and every measurement behind them →](https://jesserweigel.github.io/floatdrift/)**

Python 3.10 or later. Standard library only, at runtime and to test it.

## What this is

Seven summation algorithms, six datasets, sizes from 32 to 2048, each fitted as a power law
against n. The headline is that the textbook bounds are about the worst case and the measured
growth is nothing like them:

```
$ python3 -m floatdrift --profile fast
error against n, fitted as log10(relative error) = c + p*log10(n)
  uniform  (n draws from [0,1), condition number 1)
    naive       p=+0.5080  R2=0.6032    err 1.408e-16 -> 1.239e-15   worst 5.88 ulp
    pairwise    p=-0.0249  R2=0.0115    err 9.249e-17 -> 4.877e-17   worst 0.639 ulp
    neumaier    p=-0.0386  R2=0.0875    err 6.314e-17 -> 4.877e-17   worst 0.344 ulp
```

Naive summation on well-conditioned input grows as roughly the **square root** of n, not linearly:
the errors are random walks and they partly cancel. Pairwise and compensated summation do not grow
at all over this range.

Change the input and the picture changes completely:

```
  cancelling  (mixed signs on one scale, exact total near 1e-6)
    naive       p=+1.2341  R2=0.9402    err 1.282e-10 -> 4.213e-08   worst 1.99e+08 ulp
    neumaier    no fit: 7 of 7 sizes were exactly right           err 0 -> 0   worst 0 ulp

error against the condition number, n fixed at 512
    naive       p=+1.0001  R2=1.0000    err 8.991e-14 -> 9.045e-02
```

Against the condition number the fit is `p = 1.0001` at `R2 = 1.0000`, which is the textbook
result reproducing itself almost exactly. **The size of the sum is not what predicts the error.
The conditioning of the input is.** A naive sum of 512 badly conditioned terms is wrong in the
first decimal place.

## What makes the error a real number

The reference is computed in `Fraction`, where every double converts without loss and no addition
can round, so it is exact by construction rather than by tolerance. `verify.sh` checks that on an
input where it matters: the naive double sum of `[0.1, 0.2, -0.3, 1e16, 1.0, -1e16]` returns
`1.0` and the exact answer is `36028797018963969/36028797018963968`, so a check that accepted the
double would have been checking nothing.

Three cross checks run on every measurement: `math.fsum`, an independent `Fraction` path, and a
`decimal` computation at 200 digits **with `Inexact` trapped**, so a rounding step anywhere in the
reference raises instead of quietly returning a slightly wrong answer.

## Verifying it

```
bash scripts/verify.sh
```

No network, no third-party packages. Importing numpy would defeat the point: a numpy reduction is
pairwise, so a "naive" sum routed through it would be measurably more accurate than the thing this
project is about.

- **A sabotage suite** of 47 attacks under three gates, scored in three shapes because there are
  three ways a breakage shows: 36 must move the measurement, 7 are dormant guards whose removal
  must NOT move it while the suite fails anyway, and 4 stop the tool outright. A null control
  copies the tree into a differently named directory and requires an identical fingerprint.
- **An independent recomputation** that reproduces the published figures without importing the
  package, using `decimal` at 200 digits with `Inexact` trapped. It walks its own import graph
  with `ast` and refuses to run if anything under it reaches the package, and that detector is
  proven against four probes: a direct import, a relative import, a computed `__import__` and a
  shell-out, plus one clean file it must accept.

## Status

`bash scripts/verify.sh`, exit code 0. Pasted whole, from the run that produced it:

```text
== 1. python, standard library only
   python 3.12.3, standard library only
   PASS

== 2. unit tests
----------------------------------------------------------------------
Ran 176 tests in 0.989s

OK
   PASS

== 3. the measurement is deterministic and does not track the working directory
   FINGERPRINT eb7af0dd91e62c2a5401f1ca3b6a74d30bfe86c4bc0c1b465dd3beb6965e8f07
   identical across two runs and from a copy under a different name
   PASS

== 4. sabotage suite, three gates and a null control
47 of 47 sabotages caught (36 moved the measurement, 7 dormant, 4 stopped the tool)
SABOTAGE SUITE PASSED
   PASS

== 5. independent recomputation, importing nothing from the package
  independent: imports nothing from floatdrift, no computed and no relative import
  accepted as required: probe_clean.py
  rejected as required: probe_computed.py
  rejected as required: probe_imports.py
  rejected as required: probe_relative.py
  seed agrees: floatdrift-2026-08-15
  uniform agrees: naive exponent +0.4515, neumaier +0.0069
  loguniform agrees: naive exponent +0.9097, neumaier +0.0279
  cancelling_wide n=8192 agrees: neumaier 0.230 ulp, naive 1.17e+10 ulp
  representability agrees: 0 of 9 wide totals are exact doubles
  order dependence agrees: 495 distinct doubles from 500 orderings
  no rounding: 200 digits held every exact sum with Inexact trapped
INDEPENDENT CHECK PASSED
   PASS

== 6. the published page is not stale
  the published page matches the data (78793 bytes)
   PASS

== 7. the headline claims are true of the numbers behind them
   3 of 3 datasets give more than one distinct total under reordering (up to 47)
   on [1.0, 1e+100, 1.0, -1e+100]: naive returns 0.0, neumaier 2.0, exact 2.0
   18 instances cross checked against fsum and an exact Fraction path, 0 disagreements
   PASS

== 8. the reference arithmetic is exact, and the exactness is what changes the answer
   exact_sum agrees with an independent Fraction sum: 36028797018963969/36028797018963968
   and it had to: adding the same 6 doubles left to right gives 0.0
   PASS

== 9. the documented invocation runs and exits 0
   PASS

== 10. --json emits parseable JSON
   7 top level sections
   PASS

== 11. the README is finished and carries this script's own success line
   7397 chars, 0 problem(s)
   PASS

== 12. verify did not modify the tree it was verifying
   31 tracked files unchanged
   PASS

VERIFY PASSED: floatdrift, 12 of 12 steps
```

## Unfinished

- **Doubles only.** No `float32`, no extended precision, no fused multiply-add. The same
  experiment on binary32 would show the growth much sooner and is not run.
- **One machine, one compiler.** Every number here comes from CPython on x86-64 with the default
  rounding mode. Nothing is measured on hardware that rounds differently, and the platform's
  `float_info` is recorded rather than varied.
- **No parallel or vectorised algorithms.** Pairwise is here; a SIMD or multi-threaded reduction
  has a different error profile and is not measured.
- **The power law is a description, not a model.** Fitting `log10(error)` against `log10(n)` says
  what the growth looked like over this range on these datasets. Several fits have an R2 low
  enough to say plainly that a power law is the wrong shape for them, and the report prints the
  R2 beside every exponent so that is visible rather than buried.

## License

MIT.
