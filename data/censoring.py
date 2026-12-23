"""When a threshold was crossed, given only inspections (guide 2.5)."""
import math

import numpy as np

from objectives.survival import CENSORED, EXACT, INTERVAL


def crossing(times, values, threshold):
    """(kind, exact, lower, upper) of the first verified crossing, in seconds of exposure.

    The true crossing lies between the last reading below the threshold and the first one at or above it. A tool that
    starts above it has no usable crossing. Without any crossing, life is only known to exceed the last reading."""
    times, values = np.asarray(times, float), np.asarray(values, float)
    known = np.isfinite(values)
    order = np.argsort(times[known], kind="stable")
    t, v = times[known][order], values[known][order]
    if not len(t):
        raise ValueError("no inspection has a value")
    above = np.flatnonzero(v >= threshold)
    if not len(above):
        return CENSORED, math.nan, float(t[-1]), math.inf
    if above[0] == 0:
        raise ValueError("already above the threshold at the first inspection")
    before, after = float(t[above[0] - 1]), float(t[above[0]])
    if before == after:  # two inspections at one exposure, on either side of the threshold
        return EXACT, after, after, after
    return INTERVAL, math.nan, before, after


def remaining(record, now):
    """The same record seen from exposure `now`, or None where the label says nothing usable about it.

    Queries after the last event-free inspection are ambiguous for an interval and are left out."""
    kind, exact, lower, upper = record
    if kind == EXACT:
        return (EXACT, exact - now, 0.0, math.inf) if now < exact else None
    if now > lower:
        return None
    return kind, math.nan, lower - now, upper - now


def known_at(record, horizon):
    """Whether the event happens within `horizon` seconds: True, False, or None when the record cannot tell."""
    kind, exact, lower, upper = record
    if kind == EXACT:
        return exact <= horizon
    if lower >= horizon:
        return False
    return True if kind == INTERVAL and upper <= horizon else None
