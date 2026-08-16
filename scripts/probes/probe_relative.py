"""A probe the audit must REJECT: a relative import means this file lives inside the package."""

from . import summation


def total(values):
    return summation.neumaier(values)
