"""Roles of the released recordings (handbook 2.2, 10.2). Which tools fit, choose epochs, validate and stay unseen comes
from the registered folds. Every call that returns outcomes is a look at labels (docs/V21_DATA_EXPOSURE.md)."""
import csv
from functools import lru_cache

import data.source  # noqa: F401

from data.cohort import Labels
from data.endpoints import tails, valid_queries, wear
from data.release import folds, inputs
from v21.training.replays import Released, Replays

DATASET, COHORT = "nonastreda", "wear110"
USED = {"sharp": 0.0, "used": 1.0, "dulled": 1.0}  # "no longer sharp": readings labelled dulled before the fitted endpoint count as used


@lru_cache
def released_folds():
    return folds(DATASET, COHORT)


def rotations(fold, count=4):
    """[(fit, monitor, validation)]: the registered rotations, then for finalists each remaining training tool once."""
    from wp09 import train as wp09

    f = released_folds()[fold]
    train = sorted(f["train"])
    first = [list(r["validation"]) for r in f["inner"]]
    done = {u for v in first for u in v}
    if count == 9:
        first += [[u] for u in train if u not in done]
    if len(first) != count:
        raise ValueError(f"expected {count} rotations, found {len(first)}")
    f = dict(f, inner=[dict(validation=v) for v in first])
    out = []
    for k in range(count):
        got = wp09.roles_split(DATASET, fold, f, f"inner{k}")
        fit, monitor, validation = (tuple(sorted(got[n])) for n in ("fit", "monitor", "predict"))
        if set(fit) & set(monitor) or set(fit) & set(validation) or set(monitor) & set(validation) or set(f["test"]) & {*fit, *monitor, *validation}:
            raise AssertionError("roles overlap")
        out.append((fit, monitor, validation))
    return out


def test_tools(fold):
    return tuple(sorted(released_folds()[fold]["test"]))


@lru_cache
def publisher_classes():
    """{pass: 0 sharp, 1 used} from the published labels. They follow the wear reading, so they are no independent evidence."""
    from data.features import raw

    with (raw() / "labels.csv").open(encoding="utf-8-sig") as f:
        return {r["id"]: USED[r["image_label"]] for r in csv.DictReader(f)}


def outcomes(tools, version="released"):
    """Everything known about how these tools wore and ended."""
    tools = sorted(tools)
    ends = [e["event_id"] for u in tools for e in inputs(DATASET, COHORT)[u] if e["kind"] == "pass_end"]
    known = publisher_classes()
    return Labels(tails(DATASET, COHORT, tools, version), valid_queries(DATASET, COHORT, ends), {e: w for v in wear(tools).values() for e, w in v.items()},
                  {e: known[e.split("/")[0]] for e in ends if e.split("/")[0] in known})


@lru_cache(maxsize=2)
def source(fold, report="clauses"):
    return Released(released_folds()[fold]["train"], report)


def inner(fold, k, count=4, report="clauses", anchor="ridge", seed=0, pool=None, version="released", noise="seconds"):
    """(role, monitor, validation): outcomes of the fit and monitor tools only."""
    fit, monitor, validation = rotations(fold, count)[k]
    more = {} if pool is None else dict(pool=pool)
    return Replays(source(fold, report), fit, outcomes((*fit, *monitor), version), anchor, seed, noise=noise, **more), monitor, validation


def refit(fold, report="clauses", anchor="ridge", seed=0, pool=None, version="released", noise="seconds"):
    train = tuple(sorted(released_folds()[fold]["train"]))
    more = {} if pool is None else dict(pool=pool)
    return Replays(source(fold, report), train, outcomes(train, version), anchor, seed, noise=noise, **more), (), test_tools(fold)
