"""A probe the independence audit must ACCEPT. It imports only the standard library."""

import math
import struct


def total(values):
    return math.fsum(values)


def raw(value):
    return struct.pack(">d", value)
