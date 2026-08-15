#!/usr/bin/env python3
"""Deterministic fingerprint of everything floatdrift measures. Measurements, never verdicts.

The `fast` profile is used here on purpose. The sabotage suite runs this script once per attack,
and the published sweep takes about fifty seconds, so a full-profile fingerprint would make the
suite an hour long and nobody would run it. It is the same code over a smaller sweep, not a
different code path, so an attack that survives here would survive in publication too.

Two rules the fingerprint obeys, both learned the hard way elsewhere in this fleet.

  * No absolute path appears in it. The sabotage null control copies the tree into a differently
    named directory and requires an identical fingerprint. A fingerprint that tracks the working
    directory makes gate two free for every sabotage below it.
  * It is wide, and floats go in through `repr`, which round trips exactly. A sabotage that moves
    a result by one unit in the last place has to be visible, or the honest-looking conclusion is
    that the sabotage was a no-op and should be deleted.
"""

from __future__ import annotations

import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from floatdrift import pipeline  # noqa: E402


def main() -> int:
    payload = pipeline.run(pipeline.FAST)
    lines = pipeline.flatten(payload)

    home = os.path.expanduser("~")
    body = "\n".join(lines)
    for offender in (ROOT, home, os.getcwd()):
        if offender and offender in body:
            print(f"REFUSING: the measurement contains an absolute path ({offender!r}), which "
                  f"would make every sabotage pass gate 2 for free.", file=sys.stderr)
            return 2

    print(body)
    print(f"\nLINES {len(lines)}")
    print(f"FINGERPRINT {hashlib.sha256(body.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
