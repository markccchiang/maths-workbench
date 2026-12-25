"""Double integrals the other way round, or in polar coordinates (see gr/regions.py)."""
from .layers import entries, run as both  # noqa: F401

NAME = 'turned'


def run(p, seconds=25, probe=None):
    yield from both(p, seconds, probe, True)
