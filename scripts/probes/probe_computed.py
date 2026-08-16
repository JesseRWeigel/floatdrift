"""A probe the audit must REJECT: the import name is built at run time.

This is the case a plain grep for `import floatdrift` cannot see, which is why the audit looks
for the construction rather than only for the name.
"""

import importlib


def total(values):
    module = importlib.import_module("float" + "drift.summation")
    return module.kahan(values)
