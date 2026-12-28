"""Scores where the endpoint is known only as an interval between two readings, or as not reached (MATWI at 200 um; V21-X1). Such a forecast is judged
by the probability it gave to what was seen, never by an absolute error: nobody knows the moment itself."""
import numpy as np
import torch

from evaluation import stability
from objectives.survival import EXACT
from v21.evaluation import analysis, diagnosis, revisions
from v21.evaluation.records import lifetime
from v21.evaluation.scores import HORIZONS_S


class Limits(dict):
    """Which forecasts count, in place of {event: remaining seconds}: the values are NaN, so a score that asks for seconds shows it.
    ends: {tool: (kind, exact, lower, upper)}."""

    def __init__(self, events, ends):
        super().__init__(dict.fromkeys(events, float("nan")))
        self.ends = dict(ends)


def sides(end, tau):
    """(ahead, behind): the moments that are known to lie before the endpoint, and after it. end: seconds, or a record of an endpoint."""
    tau = np.asarray(tau, float)
    if not isinstance(end, tuple):
        return tau < end, tau >= end
    kind, exact, lower, upper = end
    return (tau < exact, tau >= exact) if kind == EXACT else (tau <= lower, tau >= upper)


def tool(rec, end, y, share=1.0):
    """Scores of one tool under one view, at the forecasts that count and are known to lie before the endpoint. share: only the first part of them."""
    kind, exact, lower, upper = end
    tau = np.asarray(rec["tau_s"], float)
    at = np.flatnonzero(np.array([str(e) in y for e in rec["events"]], bool) & sides(end, tau)[0])
    at = at[: max(1, int(np.ceil(share * len(at))))]
    if not len(at):
        return None
    now, law = torch.from_numpy(tau[at]), lifetime(rec)[torch.from_numpy(at)]
    seen = law.nll(torch.full((len(at),), int(kind)), exact - now, lower - now, upper - now)
    first, last = (exact, exact) if kind == EXACT else (lower, upper)          # the endpoint is later than `first` and not later than `last`
    risk = 1 - law.sf(torch.tensor(HORIZONS_S, dtype=torch.float64).expand(len(at), len(HORIZONS_S))).numpy()
    out = dict(n=len(at), nll=float(seen.mean()))
    for j, h in enumerate(HORIZONS_S):
        hit = last <= tau[at] + h
        told = hit | (first >= tau[at] + h)                                    # whether it came within h is known
        if told.any():
            out[f"brier{h:g}"] = float(((risk[:, j] - hit) ** 2)[told].mean())
    q = np.asarray(rec["quantiles_s"], float)[at]
    return dict(out, width90_s=float((q[:, -1] - q[:, 0]).mean()))


def natural(rec, end, y, wear):
    own = tool(rec, end, y)
    if own is None:
        return None
    own["early_nll"] = tool(rec, end, y, 1 / 3)["nll"]
    if "new" in rec:
        own.update({k: v for k, v in revisions.stability(rec).items() if k.startswith(("quiet_p", "news_p", "second"))})
    for name, got in (("wear_next_um", diagnosis.ahead(rec, wear)), ("wear_now_um", diagnosis.wear(rec, wear))):
        if got:
            own[name] = got["mae_um"]
    j = stability.jitter(dict(tau_s=rec["tau_s"]), rec["mean_s"])
    return dict(own, end_shift_p90_s=j["p90_s"]) if j else own


def measures(got, y, wear):
    """{tool: {measure: number}} of one arm, the counterpart of `analysis.measures` for exact endpoints."""
    pool = {}
    for rows in got.values():
        for r in rows:
            for u in sorted({u for u, _ in r} & set(y.ends)):
                own = natural(r[u, "natural"], y.ends[u], y, wear)
                if own is None:
                    continue
                views = {v: tool(rec, y.ends[u], y) for (w, v), rec in r.items() if w == u and v != "natural"}
                hidden, altered = [s["nll"] for v, s in views.items() if s and analysis.outage(v)], [views[v]["nll"] for v in analysis.ALTERED if views.get(v)]
                if hidden:
                    own["outage_nll"] = float(np.mean(hidden))
                if altered:
                    own["altered_nll"] = float(np.mean(altered))
                    own["criterion"] = 0.5 * own["nll"] + 0.5 * own["altered_nll"]
                pool.setdefault(u, []).append(own)
    return {u: {k: float(np.mean([r[k] for r in v if k in r])) for k in sorted({k for r in v for k in r})} for u, v in sorted(pool.items())}
