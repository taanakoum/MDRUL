"""P0: physical forecasts in which no tool ever sees its own outcome (handbook 8.5, 8.6, 10.5).

For a training tool u the ridge is fitted on the other fit tools, and the spread of its errors on those other tools is in
turn taken from ridges that leave each of them out. Monitor, validation and test tools use the ridge of all fit tools.
Three predictors: ridge on use and force descriptors, ridge on use alone (when a pass has no force), and age alone."""
import hashlib
import json
import math
from types import SimpleNamespace

import data.source  # noqa: F401
import numpy as np
import torch
from wp02.probes import fit_probe

from models.prognostics import fit_lifetime
from objectives.survival import CENSORED, EXACT, INTERVAL
from v21.data.streams import take

PENALTY, FLOOR_S, SPREAD, TOP = 0.1, 1.0, 0.05, 4.0
KEYS = ("log_a", "log_usage", "m", "s", "force", "log_age", "age_mu", "age_sd", "usage_m", "usage_s")


def spread_of(errors):
    """Location and spread of log(true / predicted), every tool with equal weight. errors: {tool: array}."""
    rows = [np.asarray(e, float) for e in errors.values() if len(e)]
    if not rows:
        raise ValueError("no tool has a usable residual")
    m = float(np.mean([e.mean() for e in rows]))
    return m, float(np.clip(math.sqrt(np.mean([np.mean((e - m) ** 2) for e in rows])), SPREAD, TOP))


def spread_mixed(rows):
    """The same by observed-data likelihood when some outcomes are censored or intervals. rows: {tool: (kind, log bounds)}
    with log bounds [N, 2] of the ratio true / predicted (equal for exact outcomes, +inf when open)."""
    from scipy.optimize import minimize
    from scipy.special import log_ndtr

    def loss(p):
        m, s, total = p[0], SPREAD + math.exp(p[1]), []
        for kind, b in rows.values():
            lo, hi = (b[:, 0] - m) / s, (b[:, 1] - m) / s
            exact = -0.5 * lo**2 - math.log(s) - 0.5 * math.log(2 * math.pi)
            above, beyond = log_ndtr(-lo), log_ndtr(-hi)
            with np.errstate(divide="ignore", invalid="ignore"):
                between = np.where(np.isinf(hi), above, above + np.log(-np.expm1(np.minimum(beyond - above, -1e-12))))
            total.append(-np.mean(np.where(kind == EXACT, exact, np.where(kind == CENSORED, above, between))))
        return float(np.mean(total))
    known = np.concatenate([b[np.isfinite(b[:, 0]), 0] for _, b in rows.values()])
    best = minimize(loss, [known.mean(), math.log(max(known.std(), 0.1))], method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000))
    return float(best.x[0]), float(np.clip(SPREAD + math.exp(best.x[1]), SPREAD, TOP))


def positive(errors):
    """Bias and spread in seconds of a normal error around a point forecast, given that a remaining life is positive; equal
    weight per tool. errors: {tool: (kind, point, lower, upper)}, with lower = upper for exact outcomes."""
    from scipy.optimize import minimize
    from scipy.special import log_ndtr

    rows = [r for r in errors.values() if len(r[1])]
    if not rows:
        raise ValueError("no tool has a usable residual")
    known = [(lo - a)[kind == EXACT] for kind, a, lo, _ in rows if (kind == EXACT).any()] or [lo - a for _, a, lo, _ in rows]
    b0 = float(np.mean([e.mean() for e in known]))
    s0 = max(10.0, math.sqrt(np.mean([np.mean((e - b0) ** 2) for e in known])))

    def loss(p):
        b, s, total = p[0] * s0, s0 * math.exp(p[1]), []
        for kind, a, lo, hi in rows:
            z, w = (lo - a - b) / s, (hi - a - b) / s
            exact = -0.5 * z**2 - math.log(s) - 0.5 * math.log(2 * math.pi)
            above, beyond = log_ndtr(-z), log_ndtr(-w)
            with np.errstate(divide="ignore", invalid="ignore"):
                between = np.where(np.isinf(w), above, above + np.log(-np.expm1(np.minimum(beyond - above, -1e-12))))
            total.append(-np.mean(np.where(kind == EXACT, exact, np.where(kind == CENSORED, above, between)) - log_ndtr((a + b) / s)))
        return float(np.mean(total)) + 1e-3 * p[1] ** 2  # keeps the flat direction of nearly exponential errors in place
    best = minimize(loss, [b0 / s0, 0.0], method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-10, maxiter=4000))
    return float(best.x[0] * s0), float(np.clip(s0 * math.exp(best.x[1]), 10.0, 1e5))


def matched(point, bias, sd):
    """(a, m, s) of the lognormal with the mean and variance of a positive normal around point + bias; a is that mean."""
    from scipy.special import log_ndtr

    z = (np.asarray(point, float) + bias) / sd
    h = np.exp(-0.5 * z**2 - 0.5 * math.log(2 * math.pi) - log_ndtr(z))  # hazard-like ratio, stable far below zero
    mean = sd * (z + h)
    far = z < -6  # there the difference z + h loses digits; the series of an exponential tail takes over
    mean = np.where(far, sd * (1 / np.abs(np.minimum(z, -6)) - 2 / np.abs(np.minimum(z, -6)) ** 3), mean)
    var = np.where(far, mean**2, np.maximum(sd**2 * (1 - h * (z + h)), 0))
    s = np.clip(np.sqrt(np.log1p(var / mean**2)), SPREAD, TOP)
    return np.maximum(FLOOR_S, mean), -0.5 * s**2, s


NOISE = ("median", "none", "mean", "seconds")


class Anchors:
    def __init__(self, series, labels, fit, kind="ridge", noise="median"):
        """series: {tool: WP02 Series}; labels: outcomes of the fit tools only; kind: "ridge", or "age" (factor A off).

        noise, how a point becomes a distribution (handbook 8.6): "median" corrects its median by the mean log error;
        "none" leaves the median at the point; "mean" puts the mean there; "seconds" uses errors in seconds, given that a
        life is positive (V21-D13): the ridge errs by a constant amount of time, not by a constant ratio."""
        if noise not in NOISE:
            raise ValueError(noise)
        self.fit, self.kind, self.noise = tuple(sorted(fit)), kind, noise
        if len(self.fit) < 3:
            raise ValueError("nested exclusion needs at least three fit tools")
        self.series, self.labels, self.cache = {u: series[u] for u in self.fit}, labels, {}
        self.context = {u: s.context for u, s in series.items()}
        self.exact = all(labels.tails[u][0] == EXACT for u in self.fit)

    # ---- predictors fitted on one set of tools ----
    def targets(self, u):
        """{event: remaining seconds} a ridge may learn from; censored tools have none."""
        return {str(e): self.labels.eligible[str(e)] for e in self.series[u].ids if str(e) in self.labels.eligible}

    def predictors(self, train):
        train = tuple(sorted(train))
        if train not in self.cache:
            y = {u: self.targets(u) for u in train}
            y = {u: v for u, v in y.items() if v}
            s = {u: self.series[u] for u in y}
            self.cache[train] = SimpleNamespace(ridge=fit_probe(s, y, "usage_abs", PENALTY), usage=fit_probe(s, y, "usage_context", PENALTY),
                                                age=fit_lifetime([self.labels.tails[u] for u in train]), units=train)
        return self.cache[train]

    def point(self, p, s):
        """(ridge, usage, age median), in seconds and at least one; `raw` keeps the ridge as the unchanged control."""
        raw = 100 * p.ridge.predict(s)
        clip = lambda x: np.maximum(FLOOR_S, x)  # noqa: E731
        usage, age = 100 * p.usage.predict(s), p.age.remaining_quantile(0.5, s.tau)
        return dict(raw=raw, ridge=clip(raw), usage=clip(usage), age=clip(age), open=dict(ridge=raw, usage=usage, age=age))

    def calibrated(self, x, stats):
        """{predictor: (a, m, s)} per event; m and s are what the residual distribution of handbook 8.8 starts from."""
        out = {}
        for k, (m, s) in stats.items():
            if self.noise == "seconds":
                out[k] = matched(x["open"][k], m, s)
            else:
                n = len(x[k])
                shift = dict(median=m, none=0.0, mean=-0.5 * s * s)[self.noise]
                out[k] = x[k], np.full(n, shift), np.full(n, s)
        return out

    def residuals(self, train):
        """{predictor: (location, spread)} from tools of `train`, each forecast by the others."""
        key = ("residual", *sorted(train))
        if key not in self.cache:
            errors, mixed, plain = ({k: {} for k in ("ridge", "usage", "age")} for _ in range(3))
            for v in sorted(train):
                s = self.series[v]
                p = self.point(self.predictors(set(train) - {v}), s)
                force = np.isfinite(s.absolute[:, :, 1]).any(1)
                kind, exact, lower, upper = self.labels.tails[v]
                y = self.targets(v)
                here = np.array([str(e) in y for e in s.ids])
                for k in errors:
                    on = here & (force if k == "ridge" else True)
                    if self.noise == "seconds":
                        on = on if kind == EXACT else (s.tau < lower) & (force if k == "ridge" else True)
                        lo = np.array([y[str(e)] for e in s.ids[on]]) if kind == EXACT else lower - s.tau[on]
                        hi = lo if kind == EXACT else upper - s.tau[on] if kind == INTERVAL else np.full(on.sum(), np.inf)
                        plain[k][v] = np.full(on.sum(), kind), p["open"][k][on], lo, hi
                    elif kind == EXACT:
                        errors[k][v] = np.log(np.array([y[str(e)] for e in s.ids[on]]) / p[k][on])
                    else:
                        on = (s.tau < lower) & (force if k == "ridge" else True)
                        lo = np.log((lower - s.tau[on]) / p[k][on])
                        hi = np.log((upper - s.tau[on]) / p[k][on]) if kind == INTERVAL else np.full(on.sum(), np.inf)
                        mixed[k][v] = np.full(on.sum(), kind), np.stack([lo, hi], 1)
            if self.noise == "seconds":
                self.cache[key] = {k: positive(v) for k, v in plain.items()}
            elif any(mixed["age"].values()) if mixed["age"] else False:
                rows = {k: {**{u: (np.full(len(e), EXACT), np.stack([e, e], 1)) for u, e in errors[k].items()}, **mixed[k]} for k in errors}
                self.cache[key] = {k: spread_mixed({u: r for u, r in v.items() if len(r[0])}) for k, v in rows.items()}
            else:
                self.cache[key] = {k: spread_of(v) for k, v in errors.items()}
        return self.cache[key]

    def scope(self, u):
        """The tools whose outcomes may shape a forecast for u."""
        out = tuple(v for v in self.fit if v != u)
        if len(out) < 3:
            raise ValueError(f"{u}: {len(out)} other fit tools; the errors of its forecast need three (each is forecast by two others)")
        return out

    # ---- the forecast along one replayed stream ----
    def trace(self, u, s):
        """Arrays per event of stream `s` (v21.data.streams), recomputed from what this replay actually delivered."""
        scope = self.scope(u)
        if u in scope:
            raise AssertionError("a tool may not help forecast itself")
        p, stats = self.predictors(scope), self.residuals(scope)
        n = len(s["time"])
        x = self.point(p, SimpleNamespace(ids=np.arange(n), tau=s["time"], absolute=s["absolute"], joint=s["joint"], context=self.context[u]))
        there, q, force = s["fresh"][:, 0], self.calibrated(x, stats), np.zeros(n)
        a, m, sd = (v.copy() for v in q["age" if self.kind == "age" else "usage"])
        if self.kind == "ridge":
            a[there], m[there], sd[there] = (v[there] for v in q["ridge"])
            force[there] = 1.0
        for i in range(1, n):  # between forecasts nothing new is computed: the last one counts down
            if not s["query"][i] and not there[i] and self.kind == "ridge":
                j = i - 1
                a[i], force[i], m[i], sd[i] = max(FLOOR_S, a[j] - (s["time"][i] - s["time"][j])), force[j], m[j], sd[j]
        out = dict(log_a=np.log(a), log_usage=np.log(q["usage"][0]), m=m, s=sd, force=force, log_age=np.log(x["age"]), age_mu=np.full(n, p.age.mu),
                   age_sd=np.full(n, p.age.sigma), usage_m=q["usage"][1], usage_s=q["usage"][2])
        return dict(out, raw=x["raw"], raw_usage=x["usage"])

    def identity(self, u):
        """What a stored forecast of u was made from."""
        y = {v: [self.labels.tails[v], sorted(self.targets(v).items())] for v in self.scope(u)}
        return dict(tool=u, scope=self.scope(u), kind=self.kind, noise=self.noise, penalty=PENALTY,
                    sha256=hashlib.sha256(json.dumps(y, default=str).encode()).hexdigest()[:16])


def stack(traces, length):
    """Pads traces to tensors [B, L]."""
    return {k: torch.from_numpy(np.stack([np.r_[t[k], np.zeros(length - len(t[k])) + (0.4 if k in ("s", "age_sd", "usage_s") else 0.0)] for t in traces])).double()
            for k in KEYS}


def without_force(base):
    """The physical forecast had the force recording not arrived: use alone (handbook 6.11, total removal)."""
    return dict(base, log_a=base["log_usage"], m=base["usage_m"], s=base["usage_s"], force=torch.zeros_like(base["force"]))


def transported(base, b):
    """The physical forecast had nothing arrived since the previous one: that one, given survival over the gap. Its
    conditional median becomes the location; the last reliable force forecast is kept, not reset (handbook 9.6)."""
    at = b["last_query"]
    first = at < 0
    old = {k: take(base[k], at) for k in ("log_a", "m", "s", "force")}
    gap = b["time"] - take(b["time"], at)
    s = torch.where(first, base["usage_s"], old["s"])
    mu = old["log_a"] + old["m"] - math.log(100)
    z = torch.where(gap > 0, (torch.log(gap.clamp_min(1e-9) / 100) - mu) / s, -torch.inf)
    log_half = torch.special.log_ndtr(-z) + math.log(0.5)
    median = 100 * torch.exp(mu - s * _ndtri_exp(log_half)) - gap
    supported = torch.special.log_ndtr(-z) > math.log(1e-6)  # otherwise the old forecast says nothing about the present
    use = ~first & supported
    log_a = torch.where(use, torch.log(median.clamp_min(FLOOR_S)) - old["m"], base["log_usage"])
    return dict(base, log_a=log_a, m=torch.where(use, old["m"], base["usage_m"]), s=torch.where(use, old["s"], base["usage_s"]),
                force=torch.where(use, old["force"], 0.0))


def _ndtri_exp(log_p):
    """Normal quantile of exp(log_p), exact in the far tail. No gradient passes: the physical forecast is not trained."""
    from scipy.special import ndtri_exp

    return torch.from_numpy(np.asarray(ndtri_exp(log_p.detach().numpy())))
