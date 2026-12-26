"""Outcomes along one stream, built apart from the inputs and only for tools whose labels the caller may see
(handbook 2.5, 7.3, 7.8). Every use on real tools is a look at labels and gets a line in docs/EXPOSURE.md."""
import numpy as np
import torch

from data.endpoints import tail
from objectives.survival import EXACT, NONE

SHARP_UM = 71.0  # the publisher calls a tool sharp below this measured wear


def outcome(u, s, trace, labels):
    """Arrays per event of stream s: remaining life, measured wear, its same-location predecessor and the class."""
    from types import SimpleNamespace

    from data.endpoints import join

    n = len(s["time"])
    packets = [SimpleNamespace(event=e, query=q, time=t) for e, q, t in zip(s["events"], s["query"], s["time"])]
    out = join(packets, labels.tails[u], labels.eligible)
    wear, used, pair = np.full(n, np.nan), np.full(n, np.nan), np.full(n, -1)
    last, of = {}, lambda e: e.split("/")[0]  # T6R7B4/end and T6R7B4/image belong to one pass
    readings = {of(k): v for k, v in labels.wear.items()}
    sharpness = {of(k): v for k, v in labels.classes.items()}
    for i, e in enumerate(s["events"]):
        photo = bool(s["fresh"][i, 1])
        # the reading taken after a pass supervises the estimate at its end and again once its photo is seen
        if of(e) in readings and (s["query"][i] or photo):
            wear[i] = readings[of(e)]
            used[i] = sharpness.get(of(e), np.nan)
            b = s["block_of"][i, 1] if photo else s["block"][i]
            j = last.get((b, photo))
            if b and j is not None and s["time"][i] > s["time"][j]:
                pair[i] = j
            last[b, photo] = i
    return dict(out, wear=wear, used=used, pair=pair)


def ending(s, labels, u):
    """What happened after the last event of a training stream, for the sequence likelihood."""
    from types import SimpleNamespace

    return tail([SimpleNamespace(time=s["time"][-1])], labels.tails[u])


def inside(s, record):
    """Number of leading events known to lie before the endpoint."""
    kind, exact, lower, _ = record
    return int((s["time"] < exact).sum() if kind == EXACT else (s["time"] <= lower).sum())


def stack(rows, length):
    fill = dict(kind=NONE, exact=np.nan, lower=0.0, upper=np.inf, wear=np.nan, used=np.nan, pair=-1)
    return {k: torch.from_numpy(np.stack([np.r_[r[k], np.full(length - len(r[k]), f)] for r in rows]).astype(np.int64 if k in ("kind", "pair") else np.float64))
            for k, f in fill.items()}


def wear_facts(labels, tools, series):
    """Numbers the wear model starts from (handbook 7.9), each the median or percentile over fit tools with equal weight."""
    first, change, rate, values = [], [], [], []
    for u in tools:
        s = series[u]
        rows = [(float(t), labels.wear[str(e)], str(e).split("/")[0].split("B")[-1]) for e, t in zip(s.ids, s.tau) if str(e) in labels.wear]
        if not rows:
            continue
        first.append(rows[0][1])
        values.append([w for _, w, _ in rows])
        pairs = [(b[0] - a[0], b[1] - a[1]) for i, b in enumerate(rows) for a in [next((r for r in rows[:i][::-1] if r[2] == b[2]), None)] if a]
        pairs = [(g, d) for g, d in pairs if g > 0]
        change += [abs(d) for _, d in pairs]
        rate += [100 * d / g for g, d in pairs]
    if not values:
        return dict(first_wear=30.0, rate=2.0, step=10.0, wear_mean=60.0, wear_sd=30.0, change_scale=5.0, rate_scale=1.0)
    mean = float(np.mean([np.mean(v) for v in values]))
    sd = float(np.sqrt(np.mean([np.mean((np.array(v) - mean) ** 2) for v in values])))
    mad = lambda x, low: max(low, 1.4826 * float(np.median(abs(np.array(x) - np.median(x))))) if len(x) else low  # noqa: E731
    positive = [r for r in rate if r > 0]
    return dict(first_wear=max(0.1, float(np.median(first))), rate=float(np.median(positive)) if positive else 1.0,
                step=max(1.0, float(np.percentile(change, 95))) if change else 1.0, wear_mean=mean, wear_sd=max(sd, 1.0),
                change_scale=mad(change, 1.0), rate_scale=mad(rate, 1e-3))
