"""P10: corrections fitted on forecasts of tools that the network never saw, averages over seeds and adapter draws, where the spread of a
forecast comes from, and intervals that cover whole tools (V3 handbook 9.6, 9.7, 10; experiment N11).

A correction for tool u is always chosen on other tools. Nothing here changes a trained number, and the raw forecast stays the primary one.
`pools` is {key: {tool: (record, outcomes)}}: the validation tools of one outer fold and seed; the outer test tool is never among them."""
import math

import numpy as np
import torch

from v3.distributions.law import Law
from v3.distributions.table import NODES, SCALE_S, STEP, Table, grid
from v3.evaluation import records
from v21.evaluation import calibration as audited

KNOTS = (0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0)
PRIOR = 4.0          # how many tools' worth of "nothing to correct" every fit starts from
LEVELS = (0.5, 0.8, 0.9, 0.95)


# ---- a monotone map of the cdf ---------------------------------------------------------------------------------------------------------
class Calibrated(Law):
    """C(F(r)) with C piecewise linear, C(0) = 0, C(1) = 1 and every slope positive, so that the corrected law still has a density:
    log f + log C'(F). Quantiles come from the inverse of C, moments from quadrature of the corrected survival function."""

    def __init__(self, law, mass):
        """mass: probability that the corrected law gives to each band of KNOTS."""
        self.law, self.mass = law, torch.as_tensor(np.asarray(mass, float))
        if not (self.mass > 0).all() or abs(float(self.mass.sum()) - 1) > 1e-9:
            raise ValueError("the bands need positive masses that sum to one")
        self.at = torch.tensor(KNOTS, dtype=torch.float64)
        self.to = torch.cat((torch.zeros(1, dtype=torch.float64), self.mass.cumsum(0)))
        self.to[-1] = 1.0
        self.slope = self.mass / self.at.diff()

    @property
    def shape(self):
        return self.law.shape

    def __getitem__(self, index):
        return Calibrated(self.law[index], self.mass)

    def _band(self, u):
        return (torch.searchsorted(self.at, u.contiguous(), right=True) - 1).clamp(0, len(self.mass) - 1)

    def log_cdf(self, r):
        low = self.law.log_cdf(r)
        k = self._band(low.exp())
        inner = (self.to[k] + (low.exp() - self.at[k]) * self.slope[k]).clamp_min(1e-300).log()
        return torch.where(k == 0, low + self.slope[0].log(), inner)       # in the first band the logarithm keeps all digits

    def log_sf(self, r):
        high = self.law.log_sf(r)
        k = self._band(self.law.log_cdf(r).exp())
        top = 1 - self.to[k + 1] + (high.exp() - (1 - self.at[k + 1])) * self.slope[k]
        return torch.where(k == len(self.mass) - 1, high + self.slope[-1].log(), top.clamp_min(1e-300).log())

    def log_pdf(self, t):
        t = torch.as_tensor(t, dtype=torch.float64)
        return self.law.log_pdf(t) + self.slope[self._band(self.law.cdf(t[..., None])[..., 0])].log()

    def quantile(self, q, steps=80):
        q = torch.as_tensor(q, dtype=torch.float64)
        k = (torch.searchsorted(self.to, q, right=True) - 1).clamp(0, len(self.mass) - 1)
        return self.law.quantile(self.at[k] + (q - self.to[k]) / self.slope[k], steps)

    def moments(self):
        x, w = (torch.from_numpy(v) for v in np.polynomial.legendre.leggauss(5))
        u = STEP * (torch.arange(NODES - 1, dtype=torch.float64)[:, None] + (x + 1) / 2)
        r = (SCALE_S * torch.sinh(u)).flatten()
        value = self.sf(r[None].expand(*self.shape, -1)) * (torch.cosh(u) * SCALE_S * STEP * w / 2).flatten()
        return value.sum(-1), (2 * r * value).sum(-1)

    def mean(self):
        return self.moments()[0]

    def variance(self):
        a, b = self.moments()
        return b - a.square()


def levels(law, t):
    """F(t) of the outcomes: the probability integral transform."""
    return law.cdf(torch.from_numpy(np.asarray(t, float))[:, None])[:, 0].numpy()


def best_map(entries, prior=PRIOR):
    """Masses of the bands with the highest equal-tool likelihood: the share of outcomes that fell into each, every tool counting once, with
    `prior` tools that fell exactly as forecast. entries: [(law, outcomes)]."""
    even = np.diff(KNOTS)
    share = [np.bincount(np.clip(np.searchsorted(KNOTS, levels(law, t), side="right") - 1, 0, len(even) - 1), minlength=len(even)) / len(t) for law, t in entries if len(t)]
    return (np.sum(share, 0) + prior * even) / (len(share) + prior)


# ---- averages over networks and draws ------------------------------------------------------------------------------------------------
def average(rows):
    """One table that stands for the plain average of several laws of the same forecasts. rows: [(tail, turn)] or [Table]."""
    laws = [r if isinstance(r, Table) else Table(*r) for r in rows]
    s, f = (torch.logsumexp(torch.stack([getattr(x, name) for x in laws]), 0) - math.log(len(laws)) for name in ("high", "low"))
    above = f > math.log(0.5)
    turn = torch.where(above.any(-1), above.int().argmax(-1), NODES)
    return Table(torch.where(torch.arange(NODES) < turn[:, None], f, s).numpy(), turn.numpy())


def table_of(law):
    from v3.distributions.table import tabulate
    return Table(**tabulate(law))


def ensemble(members):
    """The average of the published laws of several records of the same tool and view, as a record of its own."""
    first = members[0]
    if any(list(m["events"]) != list(first["events"]) for m in members):
        raise ValueError("the members answer other queries")
    law = average([table_of(records.law(m)) for m in members])
    q = torch.tensor(records.LEVELS, dtype=torch.float64)
    return dict(events=first["events"], tau_s=first["tau_s"], n_tail=law.tail.numpy().astype(np.float32), n_turn=law.turn.numpy().astype(np.int16), mean_s=law.mean().numpy(),
                quantiles_s=law.quantile(q).numpy())


# ---- where the spread comes from -------------------------------------------------------------------------------------------------------
ORDER = ("model", "adapter", "branch", "speed", "state", "inside")


def spread(means, variances, weights):
    """Total variance split in the declared order of the leading axes: one array per axis, then what is left inside. means, variances
    [A, B, ..., N]; weights: the same shape without N or with it, summing to one over the leading axes. The parts depend on this order."""
    w = np.broadcast_to(weights if np.ndim(weights) == np.ndim(means) else np.asarray(weights)[..., None], np.shape(means)).astype(float)
    m, out = np.where(w > 0, means, 0.0), []
    inside = (w * np.where(w > 0, variances, 0.0)).sum(tuple(range(m.ndim - 1)))
    while m.ndim > 1:                                                       # fold the last axis into the one before it
        total = w.sum(-2)
        inner = (w * m).sum(-2) / np.where(total > 0, total, 1.0)
        part = (w * (m - inner[..., None, :]) ** 2).sum(-2)
        out.append(part.sum(tuple(range(part.ndim - 1))) if part.ndim > 1 else part)
        m, w = inner, total
    return [*out[::-1], inside], m


def sources(members):
    """{source: variance [N]} and the total of the averaged forecast. members: [[record of every adapter draw] of every seed]; each record holds
    `parts_mean` and `parts_var` [N, branch, speed, state] with weights `parts_weight` that sum to one per forecast."""
    get = lambda k: np.stack([np.stack([np.moveaxis(np.asarray(r[k], float), 0, -1) for r in draws]) for draws in members])  # noqa: E731
    w = get("parts_weight")
    parts, mean = spread(get("parts_mean"), get("parts_var"), w / (w.shape[0] * w.shape[1]))
    return dict(zip(ORDER, parts)), mean


# ---- everything for one pool -------------------------------------------------------------------------------------------------------------
def score(law, t):
    """Scores of one tool: likelihood, CRPS, coverage and width at four levels, and both tails."""
    q = law.quantile([x for lv in LEVELS for x in ((1 - lv) / 2, (1 + lv) / 2)]).numpy()
    y = torch.from_numpy(t)
    out = dict(nll=float(-law.log_pdf(y).mean()), crps_s=float(law.crps(y).mean()), mae_s=float(np.abs(law.mean().numpy() - t).mean()))
    for j, lv in enumerate(LEVELS):
        lo, hi = q[:, 2 * j], q[:, 2 * j + 1]
        out[f"cover{lv * 100:g}"], out[f"width{lv * 100:g}_s"] = float(((t >= lo) & (t <= hi)).mean()), float((hi - lo).mean())
        out[f"below{lv * 100:g}"], out[f"above{lv * 100:g}"] = float((t < lo).mean()), float((t > hi).mean())
    return out


def corrected(pool):
    """{name: {tool: (law at the known outcomes, what was fitted, tools it was fitted on)}}."""
    entries = {}
    for u, (r, y) in pool.items():
        keep, t = audited.known(r, y)
        entries[u] = records.law(r)[torch.from_numpy(keep).nonzero()[:, 0]], t
    out = dict(raw={u: (law, None, []) for u, (law, _) in entries.items()})
    for name, fit, apply in (("map", best_map, Calibrated), ("smooth hazard", audited.best_shape, lambda law, p: audited.Reshaped(law, *p))):
        out[name] = {}
        for u in entries:
            others = [v for v in entries if v != u]
            p = fit([entries[v] for v in others])
            out[name][u] = apply(entries[u][0], p), np.asarray(p, float).tolist(), others
    return out, {u: t for u, (_, t) in entries.items()}


def intervals(pool, level=0.9):
    """{tool: its interval [N, 2] widened by the largest excess of enough other tools, or None with the reason}. One score per tool: the
    result covers every query of a new exchangeable tool at once, and nothing is claimed where too few tools exist."""
    entries = {u: (records.law(r), *audited.known(r, y)) for u, (r, y) in pool.items()}
    score_of = {u: audited.excess(law[torch.from_numpy(keep).nonzero()[:, 0]], t, level) for u, (law, keep, t) in entries.items()}
    out = {}
    for u, (law, _, _) in entries.items():
        factor, index, fine = audited.conformal([s for v, s in score_of.items() if v != u], level)
        out[u] = dict(factor=factor if fine else None, index=index, tools=len(pool) - 1, interval=audited.widened(law, max(1.0, factor), level) if fine else None,
                      reason=None if fine else f"the {level:.0%} order statistic is number {index} of {len(pool) - 1} tools")
    return out


def frozen(pool):
    """The correction that a locked forecast gets: fitted on all validation tools of its fold, none of which is the test tool."""
    entries = []
    for r, y in pool.values():
        keep, t = audited.known(r, y)
        entries.append((records.law(r)[torch.from_numpy(keep).nonzero()[:, 0]], t))
    return dict(map=best_map(entries).tolist(), hazard=[float(x) for x in audited.best_shape(entries)], tools=sorted(pool), knots=list(KNOTS), prior=PRIOR)


__all__ = ["Calibrated", "average", "best_map", "corrected", "ensemble", "frozen", "grid", "intervals", "score", "sources", "spread"]
