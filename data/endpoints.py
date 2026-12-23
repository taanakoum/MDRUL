"""Outcome records, kept apart from inputs. Every call here is a look at labels (docs/EXPOSURE.md)."""
import math

import numpy as np
import torch

from data.censoring import crossing, remaining
from data.release import _read, config, outcomes
from objectives.survival import CENSORED, EXACT, INTERVAL, KINDS, NONE

CODES = {v: k for k, v in KINDS.items()}
WEAR_UM = 110.0


def readings(tools):
    """{tool: [{event_id, tau_s, wear_um}]} of Nonastreda's published wear table."""
    records = _read(config()["nonastreda"]["wear"])["trajectories"]
    return {u: records[u] for u in tools}


def wear(tools):
    """{tool: {pass-end event: flank wear in um}}. A training target and a score, never an input."""
    return {u: {r["event_id"]: float(r["wear_um"]) for r in rows if r["wear_um"] is not None}
            for u, rows in readings(tools).items()}


def tails(dataset, cohort, tools, version="released"):
    """{tool: (kind, exact, lower, upper)} in seconds of exposure.

    released: the cohort's own endpoint, exact. inspection: the interval between the wear readings around 110 um."""
    if version == "released":
        rows = {r["tool"]: r for r in outcomes(dataset, cohort)["tails"] if r["tool"] in set(tools)}
        if set(rows) != set(tools) or any(r["endpoint_kind"] != "exact" for r in rows.values()):
            raise ValueError("expected one exact endpoint per tool")
        return {u: (EXACT, float(r["endpoint_s"]), float(r["endpoint_s"]), float(r["endpoint_s"])) for u, r in rows.items()}
    if version != "inspection" or dataset != "nonastreda":
        raise ValueError(f"no endpoint version {version} for {dataset}")
    return {u: crossing([r["tau_s"] for r in rows], [np.nan if r["wear_um"] is None else r["wear_um"] for r in rows],
                        WEAR_UM) for u, rows in readings(tools).items()}


def valid_queries(dataset, cohort, events):
    """{event: remaining life} of the released, eligible forecasts among `events` (an iterable of event IDs)."""
    keep = set(events)
    return {r["event_id"]: float(r["rul_s"]) for r in outcomes(dataset, cohort)["landmarks"]
            if r["rul_valid"] and r["event_id"] in keep}


def join(packets, record, eligible=None):
    """Outcome of every forecast of one tool: arrays kind, exact, lower, upper. Eligible limits it to released queries."""
    n = len(packets)
    out = dict(kind=np.zeros(n, int), exact=np.full(n, math.nan), lower=np.zeros(n), upper=np.full(n, math.inf))
    for i, p in enumerate(packets):
        if not p.query or (eligible is not None and p.event not in eligible):
            continue
        r = remaining(record, p.time)
        if r is not None:
            out["kind"][i], out["exact"][i], out["lower"][i], out["upper"][i] = r
    return out


def tail(packets, record):
    """What happens after the last event of a training sequence: kind, gap, lower and upper."""
    kind, exact, lower, upper = record
    last = packets[-1].time
    if kind == EXACT:
        if last >= exact:
            raise ValueError("the sequence runs past its endpoint")
        return dict(kind=kind, gap=exact - last, lower=0.0, upper=math.inf)
    return dict(kind=kind, gap=math.nan, lower=max(lower - last, 0.0), upper=upper - last)


def before_end(events, record):
    """Events known to happen before the endpoint. For an interval, those up to the last event-free inspection."""
    kind, exact, lower, _ = record
    return [e for e in events if (e.time < exact if kind == EXACT else e.time <= lower)]


def stack(rows, length, device=None):
    """Pad per-tool outcome arrays to one batch."""
    fill = dict(kind=NONE, exact=math.nan, lower=0.0, upper=math.inf)
    return {k: torch.tensor(np.stack([np.concatenate((r[k], np.full(length - len(r[k]), f))) for r in rows]),
                            dtype=torch.long if k == "kind" else torch.float64, device=device) for k, f in fill.items()}


def mean_log_life(joined):
    """Start value of the experts' location: mean log(remaining / 100 s) per tool, then over tools.

    Censored forecasts enter through their lower bound only when a tool has nothing better."""
    per_tool = []
    for r in joined.values():
        kind = r["kind"]
        value = np.where(kind == EXACT, r["exact"], np.where(kind == INTERVAL, (r["lower"] + r["upper"]) / 2, r["lower"]))
        use = np.isin(kind, (EXACT, INTERVAL)) if np.isin(kind, (EXACT, INTERVAL)).any() else kind == CENSORED
        use &= value > 0
        if use.any():
            per_tool.append(np.mean(np.log(value[use] / 100)))
    if not per_tool:
        raise ValueError("no fit tool has a usable outcome")
    return float(np.mean(per_tool))
