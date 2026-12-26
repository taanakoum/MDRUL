"""Corrections fitted on inner out-of-fold forecasts only: scale, shape of the hazard, blends, conformal intervals
(handbook 8.5, 8.6, 9.4, 9.6, 9.7; experiment V21-P1).

A forecast of tool u is always corrected by numbers chosen on other tools. `pools` is {key: {tool: (records, outcomes)}}: the
validation tools of one outer fold and seed, whose own outer test tool is never among them."""
import itertools
import math

import numpy as np
import torch

from v21.evaluation.records import Integrated, lifetime

SCALES = np.round(np.arange(0.5, 2.0001, 0.05), 2)
WP09_SCALES = np.round(np.arange(0.5, 3.0001, 0.05), 2)
STEP = 0.05


def known(r, y):
    """(rows with a positive known outcome, their outcomes)"""
    keep = np.array([y.get(e) is not None and y[e] > 0 for e in r["events"]])
    return keep, np.array([y[e] for e in r["events"][keep]], float)


def nll(life, t):
    return float(-life.log_pdf(torch.from_numpy(t)).mean())


def held_out(pool, fit, apply):
    """{tool: corrected}: fit(other tools' entries) -> parameters, apply(own entry, parameters)."""
    if len(pool) < 2:
        raise ValueError("a correction needs at least one other tool")
    return {u: apply(pool[u], fit([v for w, v in pool.items() if w != u])) for u in pool}


# ---- scale (9.4, 9.6) ------------------------------------------------------------------------------------------------
def best_scale(entries, keep_mean=False, scales=SCALES):
    """The factor on all component spreads with the lowest equal-tool likelihood loss. entries: [(life, outcomes)]."""
    cost = [np.mean([nll(life.scaled(float(c), keep_mean), t) for life, t in entries]) for c in scales]
    return float(scales[int(np.argmin(cost))])


def wp09_scale(entries, level=0.9):
    """WP09's rule: the smallest factor on log distances to the median that reaches 90% equal-tool coverage, or None."""
    rows = [(np.log(life.quantile([(1 - level) / 2, 0.5, (1 + level) / 2]).numpy()), np.log(t)) for life, t in entries]
    for c in WP09_SCALES:
        cover = np.mean([np.mean((t >= q[:, 1] + c * (q[:, 0] - q[:, 1])) & (t <= q[:, 1] + c * (q[:, 2] - q[:, 1]))) for q, t in rows])
        if cover >= level:
            return float(c)
    return None


def bisect(low, high, below, steps=80):
    """The point between low and high (seconds, any shape) where `below` turns from True to False, on a log scale."""
    lo, hi = torch.log(low.clamp_min(1e-9)), torch.log(high.clamp_min(1e-9))
    for _ in range(steps):
        mid = (lo + hi) / 2
        on = below(mid.exp())
        lo, hi = torch.where(on, mid, lo), torch.where(on, hi, mid)
    return ((lo + hi) / 2).exp()


# ---- one smooth change of the cumulative hazard (8.9) ----------------------------------------------------------------
class Reshaped(Integrated):
    """S'(r) = exp(-exp(a) H(r)^b) with H = -log S: a smooth calibration of the whole hazard with two numbers."""

    def __init__(self, life, a, b):
        self.life, self.a, self.b = life, float(a), float(b)

    def __getitem__(self, index):
        return Reshaped(self.life[index], self.a, self.b)

    def log_sf(self, r):
        return -math.exp(self.a) * (-self.life.log_sf(r)).clamp_min(0) ** self.b

    def sf(self, r):
        return self.log_sf(r).exp()

    def log_pdf(self, t):
        t = torch.as_tensor(t, dtype=torch.float64)
        log_s = self.life.log_sf(t[..., None])[..., 0]
        h = (-log_s).clamp_min(1e-300)
        return self.a + math.log(self.b) + (self.b - 1) * h.log() + self.life.log_pdf(t) - log_s - math.exp(self.a) * h**self.b

    def quantile(self, q):
        h = (-torch.log1p(-torch.as_tensor(q, dtype=torch.float64)) * math.exp(-self.a)) ** (1 / self.b)
        middle = self.life.quantile([0.5]).expand(-1, len(h))
        return bisect(middle * 1e-6, middle * 1e8, lambda r: -self.life.log_sf(r) < h)


def best_shape(entries):
    from scipy.optimize import minimize
    rows = [(life.log_sf(torch.from_numpy(t)[:, None])[:, 0].numpy(), life.log_pdf(torch.from_numpy(t)).numpy()) for life, t in entries]

    def cost(p):
        a, b, each = p[0], math.exp(p[1]), []
        for log_s, log_f in rows:
            h = np.maximum(-log_s, 1e-300)
            each.append(-np.mean(a + math.log(b) + (b - 1) * np.log(h) + log_f - log_s - math.exp(a) * h**b))
        return float(np.mean(each)) + 1e-3 * (p[0] ** 2 + p[1] ** 2)
    x = minimize(cost, [0.0, 0.0], method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-8, maxiter=2000)).x
    return float(x[0]), float(math.exp(x[1]))


# ---- blends (8.5, 8.6) -----------------------------------------------------------------------------------------------
def simplex(parts, step=STEP):
    """All non-negative weights on the grid that sum to one."""
    n = round(1 / step)
    return [np.array(w) / n for w in itertools.product(range(n + 1), repeat=parts) if sum(w) == n]


def best_stack(entries, step=STEP):
    """entries: [([life of every part], outcomes)] per tool. The weights with the lowest equal-tool likelihood loss."""
    logs = [np.stack([p.log_pdf(torch.from_numpy(t)).numpy() for p in parts]) for parts, t in entries]
    top = [x.max(0) for x in logs]
    grid = simplex(len(logs[0]), step)
    cost = [np.mean([-np.mean(m + np.log(w @ np.exp(x - m) + 1e-300)) for x, m in zip(logs, top)]) for w in grid]
    return grid[int(np.argmin(cost))]


class Blend(Integrated):
    """Weighted average of distributions of any kind."""

    def __init__(self, parts, weights):
        self.parts, self.weights = list(parts), [float(w) for w in weights]
        if abs(sum(self.weights) - 1) > 1e-9 or min(self.weights) < 0:
            raise ValueError("weights must be non-negative and sum to one")

    def __getitem__(self, index):
        return Blend([p[index] for p in self.parts], self.weights)

    def _used(self):
        return [(w, p) for w, p in zip(self.weights, self.parts) if w]

    def sf(self, r):
        return sum(w * p.sf(r) for w, p in self._used())

    def log_sf(self, r):
        return torch.logsumexp(torch.stack([p.log_sf(r) + math.log(w) for w, p in self._used()], -1), -1)

    def log_pdf(self, t):
        return torch.logsumexp(torch.stack([p.log_pdf(t) + math.log(w) for w, p in self._used()], -1), -1)

    def mean(self):
        return sum(w * p.mean() for w, p in self._used())

    def quantile(self, q):
        """Between the smallest and the largest quantile of the parts."""
        q = torch.as_tensor(q, dtype=torch.float64)
        rows = torch.stack([p.quantile(q) for _, p in self._used()])
        return bisect(rows.amin(0) * (1 - 1e-9), rows.amax(0) * (1 + 1e-9), lambda r: self.log_sf(r) > torch.log1p(-q))


# ---- conformal intervals over tools (9.7) ----------------------------------------------------------------------------
def excess(life, t, level=0.9):
    """The largest factor by which any true value of one tool lies outside its interval, in log distance to the median."""
    q = np.log(life.quantile([(1 - level) / 2, 0.5, (1 + level) / 2]).numpy())
    d = np.log(t) - q[:, 1]
    return float(np.max(np.where(d < 0, d / (q[:, 0] - q[:, 1]), d / (q[:, 2] - q[:, 1]))))


def conformal(scores, level=0.9):
    """(factor, index, supported): the order statistic ceil((n + 1) level) of one score per tool. It covers all queries of a
    new exchangeable tool at once; with fewer than 9 tools the 90% index does not exist and nothing is claimed."""
    n = len(scores)
    index = math.ceil((n + 1) * level - 1e-9)
    return (float(np.sort(scores)[index - 1]), index, True) if index <= n else (math.inf, index, False)


def widened(life, factor, level=0.9):
    q = np.log(life.quantile([(1 - level) / 2, 0.5, (1 + level) / 2]).numpy())
    return np.exp(np.stack([q[:, 1] + factor * (q[:, 0] - q[:, 1]), q[:, 1] + factor * (q[:, 2] - q[:, 1])], 1))


# ---- everything at once ----------------------------------------------------------------------------------------------
def corrected(pool, partners=()):
    """{name: {tool: distribution over the rows with known outcomes}}, each chosen on the other tools of the pool.
    pool: {tool: (record, outcomes)}; partners: records of other forecasts of the same queries, [{tool: record}]."""
    entries = {}
    for u, (r, y) in pool.items():
        keep, t = known(r, y)
        pick = torch.from_numpy(keep)
        parts = [lifetime(r)[pick]]
        for p in partners:
            if list(p[u]["events"]) != list(r["events"]):
                raise ValueError(f"{u}: the partner answers other queries")
            parts.append(lifetime(p[u])[pick])
        entries[u] = parts, t
    first = {u: (parts[0], t) for u, (parts, t) in entries.items()}
    out = dict(raw=({u: v[0] for u, v in first.items()}, {u: None for u in first}))

    def add(name, source, fit, apply):
        params = held_out(source, fit, lambda e, p: (apply(e[0], p), p))
        out[name] = {u: v[0] for u, v in params.items()}, {u: v[1] for u, v in params.items()}
    if hasattr(next(iter(first.values()))[0], "scaled"):
        add("scaled", first, best_scale, lambda d, c: d.scaled(c))
        add("scaled, mean kept", first, lambda e: best_scale(e, True), lambda d, c: d.scaled(c, True))
    add("smooth hazard", first, best_shape, lambda d, p: Reshaped(d, *p))
    if partners:
        add("stack", entries, best_stack, Blend)
    return out
