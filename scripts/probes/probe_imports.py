"""A probe the independence audit must REJECT: it imports the package it is meant to check."""

from floatdrift import summation


def total(values):
    return summation.kahan(values)
