"""Roles and outcomes of MATWI (handbook 2.3). Every call of `outcomes` is a look at labels (docs/V21_DATA_EXPOSURE.md).

Endpoint: the end of the recording, by its release name `end_of_recorded_cutting_v1`. It is not a failure and not a wear limit.
Wear: the publishers' readings of kind "flank_wear" and "flank_wear+adhesion". Pure "adhesion" is built-up material, another
mechanism with readings up to 750 um, and is left out unless `kinds` asks for it. In Set17 every insert keeps its own readings."""
import csv
import math
from functools import lru_cache

import data.source  # noqa: F401
import numpy as np

from data.censoring import crossing
from data.cohort import Labels
from data.endpoints import tails, valid_queries
from data.release import folds
from v21.matwi import features
from v21.matwi.source import Recorded, settings_of
from v21.training import crossfit
from v21.training.replays import Replays

FLANK, LIMIT_UM = ("flank_wear", "flank_wear+adhesion"), 200.0
ROTATIONS = 4


class Toward(crossfit.Anchors):
    """The physical forecast of an endpoint that the release does not count down to (outcomes with version "wear200"). A ridge learns the time
    to the middle of the interval in which the tool passed the limit, and nothing from a tool that never did; the spread of its errors comes
    from the likelihood of the intervals and of the open ends, as before."""

    def targets(self, u):
        out = super().targets(u)
        if not any(math.isnan(v) for v in out.values()):
            return out
        kind, exact, lower, upper = self.labels.tails[u]
        if kind == crossfit.CENSORED:
            return {}
        end, last = (exact, exact) if kind == crossfit.EXACT else ((lower + upper) / 2, lower)
        at = dict(zip(map(str, self.series[u].ids), map(float, self.series[u].tau)))
        return {e: end - at[e] for e in out if at[e] <= last and at[e] < end}


class Cutting(Replays):
    """Replays whose events carry the published cutting speed, feed and depth where the source says so."""

    def __init__(self, source, fit, *a, **k):
        super().__init__(source, fit, *a, **k)
        self.anchors = Toward(source.series, self.labels, self.fit, self.kind, self.noise)

    def item(self, u, *a, **k):
        i = super().item(u, *a, **k)
        if getattr(self.source, "known", False):
            i.stream["regime"] = np.tile(settings_of()[u], (len(i.stream["time"]), 1))
        return i


@lru_cache(maxsize=1)
def released_folds():
    return folds("matwi")


def test_tools(fold):
    return tuple(sorted(released_folds()[fold]["test"]))


def rotations(fold):
    """[(fit, monitor, validation)] with WP09's own split of the released inner folds."""
    from wp09 import train as wp09

    f, out = released_folds()[fold], []
    for k in range(len(f["inner"])):
        got = wp09.roles_split("matwi", fold, f, f"inner{k}")
        fit, monitor, validation = (tuple(sorted(got[n])) for n in ("fit", "monitor", "predict"))
        if set(fit) & {*monitor, *validation} or set(monitor) & set(validation) or set(f["test"]) & {*fit, *monitor, *validation}:
            raise AssertionError("roles overlap")
        out.append((fit, monitor, validation))
    return out


@lru_cache(maxsize=1)
def table():
    """{photo file: (wear in um, kind)} as published."""
    path = features.folder() / "labels.csv"
    with path.open(encoding="utf-8-sig") as f:
        return {r["ImageFile"].removeprefix("MATWI/"): (float(r["wear"]), r["type"]) for r in csv.DictReader(f) if r["ImageFile"] and r["wear"]}


def wear(tools, kinds=FLANK):
    """{tool: {pass: um}}. A photo's reading belongs to the pass it follows in the release; with two photos of one insert the
    later one counts. A photo that does not say which insert it shows gives no reading."""
    out = {}
    for u in tools:
        mine, called = out.setdefault(u, {}), features.names(u)
        for e in features.released()[u]:
            if e["kind"] == "inspection" and e["source_id"] in table():
                (um, kind), name = table()[e["source_id"]], called[e["event_id"]].split("/")[0]
                if kind in kinds and not name.endswith("B0"):
                    mine[f"{name}/end"] = um
    return out


def outcomes(tools, version="released", kinds=FLANK):
    """version "released": the end of the recording. "wear200": the first reading of at least 200 um on position 1, known as an interval
    between two readings, or as not reached by the last reading. Then `eligible` still says which forecasts count, but its seconds are NaN:
    the release counts down to the end of the recording, which is another endpoint."""
    tools = sorted(tools)
    called = {i: n for u in tools for i, n in features.names(u).items() if n.endswith("/end")}
    eligible = {called[i]: v for i, v in valid_queries("matwi", "release", called).items()}
    readings = wear(tools, kinds)
    ends = tails("matwi", "release", tools)
    if version == "wear200":
        at = {called[e["event_id"]]: float(e["tau_s"]) for u in tools for e in features.released()[u] if e["kind"] == "pass_end"}
        for u in tools:
            rows = [(at[n], um) for n, um in readings[u].items() if n in at]
            ends[u] = crossing(*zip(*rows), LIMIT_UM)
        eligible = dict.fromkeys(eligible, math.nan)
    elif version != "released":
        raise ValueError(version)
    return Labels(ends, eligible, {k: v for r in readings.values() for k, v in r.items()}, {})


def source(fold, window="last", known=False, report="clauses"):
    s = Recorded(released_folds()[fold]["train"], report, window)
    s.known = known
    s.name += "/settings" * known
    return s


def inner(fold, k, window="last", known=False, version="released", report="clauses", **options):
    """(role, monitor, validation): outcomes of the fit and monitor tools only."""
    fit, monitor, validation = rotations(fold)[k]
    return Cutting(source(fold, window, known, report), fit, outcomes((*fit, *monitor), version), **options), monitor, validation


def refit(fold, window="last", known=False, version="released", report="clauses", **options):
    train = tuple(sorted(released_folds()[fold]["train"]))
    return Cutting(source(fold, window, known, report), train, outcomes(train, version), **options), (), test_tools(fold)
