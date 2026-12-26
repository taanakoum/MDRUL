"""Forecasts on disk (handbook 12, 15). A record holds what a model said at every pass end and never an outcome; scores are
computed later from the files. One file per run and role, written once."""
import hashlib
import json
import math
import os
from pathlib import Path

import data.source  # noqa: F401
import numpy as np
import torch
from wp05.pilot import suites

from v21.data.events import NATURAL, Spec
from v21.evaluation.piecewise import Piecewise
from v21.models.lifetime import EDGES, Lifetime
from v21.training.replays import monitor_views

FORBIDDEN = ("y", "exact", "end", "target", "life_true", "outcome")
NAMES = ("natural", "no_force_8x5", "no_force_feed_8x5", "no_photo_16x5", "gap_16x5", "cover_24x5", "late_1", "wrong_words_16x5", "no_both_24x3")


def views(name):
    """{label: Spec}. "natural"; "monitor": the nine fixed views; "small" and "large": WP05's 16 and 88 views; "severity":
    each corruption at both levels over the same passes."""
    if name == "natural":
        return {"natural": Spec()}
    if name == "monitor":
        return dict(zip(NAMES, monitor_views()))
    if name in ("small", "large"):
        return {k: Spec(v, "natural" if v == NATURAL else "registered") for k, v in suites(name == "large")}
    if name == "severity":
        out = {f"force/{k}/{lv}": Spec(NATURAL, "degraded", 10, 10, force=f"force-{k}-{lv}") for k in ("hbnoise", "hbgap", "hbflat") for lv in ("moderate", "severe")}
        return out | {f"photo/{k}/{lv}": Spec(NATURAL, "degraded", 10, 10, image=f"image-{k}-{lv}") for k in ("hbblur", "hbcover") for lv in ("moderate", "severe")}
    raise ValueError(name)


def age_only(stream, base):
    """The conditional lifetime distribution of the fit tools."""
    q = np.flatnonzero(stream["query"])
    return dict(events=np.array([str(stream["events"][i]) for i in q]), tau_s=np.asarray(stream["time"], float)[q], age_mu=base["age_mu"][q], age_sd=base["age_sd"][q])


def record(stream, life, **more):
    """stream: one item's stream; life: Lifetime over its events [L] or [1, L]. Keeps the pass ends only."""
    q = np.flatnonzero(stream["query"])
    flat = lambda x: x.detach().reshape(-1, x.shape[-1])[torch.from_numpy(q)].numpy()  # noqa: E731
    out = dict(events=np.array([str(stream["events"][i]) for i in q]), tau_s=np.asarray(stream["time"], float)[q])
    if isinstance(life, Piecewise):
        return dict(out, log_hazard=flat(life.log_hazard), edges=np.array(life.edges, float))
    out.update(log_weight=flat(life.log_weight), mu=flat(life.mu), sd=flat(life.sd))
    if life.eta is not None:
        out["eta"], out["edges"] = flat(life.eta), np.array(life.edges, float)
    for k, v in more.items():
        v = v.detach().numpy() if torch.is_tensor(v) else np.asarray(v)
        out[k] = (v[0] if v.shape[0] == 1 and v.shape[1:2] == (len(stream["time"]),) else v)[q]
    return out


class Integrated:
    """Mean and CRPS by quadrature, for distributions that offer sf and quantile."""

    def _integral(self, f, points=400):
        """Integral over r of f(survival), with the substitution of a quantile grid and a closed far end."""
        top = self.quantile([1 - 1e-9])[..., 0]
        x, w = np.polynomial.legendre.leggauss(points)
        x, w = torch.from_numpy((x + 1) / 2), torch.from_numpy(w / 2)
        r = top[..., None] * x**3  # dense where the survival curve starts
        return (f(self.sf(r), r) * w * 3 * x**2).sum(-1) * top

    def mean(self):
        return self._integral(lambda s, r: s)

    def crps(self, y):
        """Split at the outcome, so each piece is smooth."""
        x, w = np.polynomial.legendre.leggauss(400)
        x, w = torch.from_numpy((x + 1) / 2), torch.from_numpy(w / 2)
        low, span = y[..., None] * x, self.quantile([1 - 1e-9])[..., 0].maximum(y) - y
        high = y[..., None] + span[..., None] * x**3
        return ((1 - self.sf(low)).square() * w).sum(-1) * y + (self.sf(high).square() * w * 3 * x**2).sum(-1) * span


class Remaining(Integrated):
    """What a lognormal whole life says at age t, given that the tool is still alive: S(t + r) / S(t)."""

    def __init__(self, mu, sd, tau_s):
        self.mu, self.sd, self.t = mu, sd, tau_s

    def __getitem__(self, index):
        return Remaining(self.mu[index], self.sd[index], self.t[index])

    def _z(self, seconds):
        return (torch.log(seconds.clamp_min(1e-9) / 100) - self.mu) / self.sd

    def log_sf(self, r):
        return torch.special.log_ndtr(-(torch.log((self.t[..., None] + r).clamp_min(1e-9) / 100) - self.mu[..., None]) / self.sd[..., None]) \
            - torch.special.log_ndtr(-self._z(self.t))[..., None]

    def sf(self, r):
        return self.log_sf(r).exp()

    def log_pdf(self, r):
        z = self._z(self.t + r)
        return -0.5 * z**2 - 0.5 * math.log(2 * math.pi) - torch.log(self.sd * (self.t + r)) - torch.special.log_ndtr(-self._z(self.t))

    def quantile(self, q):
        """[..., Q], exact far beyond typical lives, where the survival probability itself underflows."""
        from scipy.special import ndtri_exp
        left = torch.special.log_ndtr(-self._z(self.t))[..., None] + torch.log1p(-torch.as_tensor(q, dtype=torch.float64))
        z = -torch.from_numpy(np.asarray(ndtri_exp(left.numpy())))
        return (100 * torch.exp(self.mu[..., None] + self.sd[..., None] * z) - self.t[..., None]).clamp_min(0)


def lifetime(r):
    t = lambda k: torch.from_numpy(np.asarray(r[k], float))  # noqa: E731
    if "n_tail" in r:  # a forecast of V3
        from v3.evaluation.records import law
        return law(r)
    if "age_mu" in r:
        return Remaining(t("age_mu"), t("age_sd"), t("tau_s"))
    if "log_hazard" in r:
        return Piecewise(t("log_hazard"), r["edges"].tolist())
    return Lifetime(t("log_weight"), t("mu"), t("sd"), t("eta") if "eta" in r else None, tuple(r["edges"].tolist()) if "edges" in r else EDGES)


def write(path, header, rows):
    """rows: {(tool, view): record}. Refuses outcomes and refuses to replace an existing file."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    data = {}
    for (u, v), r in rows.items():
        bad = set(r) & set(FORBIDDEN)
        if bad:
            raise ValueError(f"a forecast file may not hold outcomes: {sorted(bad)}")
        data.update({f"{u}|{v}|{k}": x for k, x in r.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    side = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(side, header=np.array(json.dumps(header, sort_keys=True, default=str)), **data)
    os.replace(side, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    """(header, {(tool, view): record})"""
    rows = {}
    with np.load(path, allow_pickle=False) as f:
        header = json.loads(str(f["header"]))
        for name in f.files:
            if name != "header":
                u, v, k = name.split("|")
                rows.setdefault((u, v), {})[k] = f[name]
    return header, rows
