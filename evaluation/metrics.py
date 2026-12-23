"""Scores per tool first, then the plain mean over tools. Base numbers come from WP09's own scorer functions."""
import math

import data.source  # noqa: F401
import numpy as np
from scipy.special import ndtr
from wp09.score import boot, tool_metrics

from models.prognostics import Mixture

NEAR_S = 600.0
LEVELS = (0.5, 0.8, 0.9, 0.95)


def pick(p, y):
    """One forecast record limited to the events that have a true value, with those values. y: {event: seconds}."""
    keep = [i for i, e in enumerate(p["events"]) if y.get(e) is not None and y[e] > 0]
    out = {k: [v[i] for i in keep] if isinstance(v, list) and len(v) == len(p["events"]) else v for k, v in p.items()}
    return out, np.array([y[p["events"][i]] for i in keep], float)


def mixture(p, base=None, g=1.0):
    return Mixture(np.array(p["gamma"]), np.array(p["mu"]), np.array(p["sd"]), base, np.array(p["tau_s"]), g)


def crps(p, y):
    """Exact for a lognormal mixture: E|X - y| - E|X - X'| / 2."""
    w, mu, s = (np.array(p[k], float) for k in ("gamma", "mu", "sd"))
    m = 100 * np.exp(mu + s**2 / 2)
    z = (np.log(y / 100)[:, None] - mu) / s
    first = (w * (y[:, None] * (2 * ndtr(z) - 1) + m * (1 - 2 * ndtr(z - s)))).sum(-1)
    d, r = mu[:, :, None] - mu[:, None], np.sqrt(s[:, :, None] ** 2 + s[:, None] ** 2)
    pair = m[:, :, None] * (2 * ndtr((d + s[:, :, None] ** 2) / r) - 1)
    return first - 0.5 * (w[:, :, None] * w[:, None] * (pair + pair.transpose(0, 2, 1))).sum((1, 2))


def forecast(p, y, scale=1.0, thresholds=None):
    """All remaining-life scores of one tool under one view."""
    p, y = pick(p, y)
    if not len(y):
        return None
    out = tool_metrics(p, y, scale, thresholds or {})
    e, near = np.array(p["mean"]) - y, y <= NEAR_S
    over = np.maximum(e, 0)
    out.update(median_mae_s=float(np.mean(abs(np.array(p["median"]) - y))), life_s=float(np.mean(np.array(p["tau_s"]) + y)))
    if near.any():
        out.update(near_n=int(near.sum()), near_over_s=float(over[near].mean()), near_over_rate=float((e[near] > 0).mean()),
                   near_bias_s=float(e[near].mean()), near_over_p90_s=float(np.quantile(over[near], 0.9)),
                   near_median_over_s=float(np.maximum(np.array(p["median"]) - y, 0)[near].mean()))
    if "gamma" in p:
        m = mixture(p)
        out["crps_s"] = float(crps(p, y).mean())
        out["brier300"] = float(np.mean((m.cdf(300.0) - (y <= 300)) ** 2))
        for level in LEVELS:
            lo, hi = m.quantile((1 - level) / 2), m.quantile((1 + level) / 2)
            out[f"coverage{100 * level:g}"] = float(np.mean((y >= lo) & (y <= hi)))
            out[f"width{100 * level:g}_s"] = float(np.mean(hi - lo))
    return out


def summary(per_tool, key="mae_s"):
    """Equal-tool mean, spread, worst tool, and how the tool's bias follows its true life."""
    rows = {u: r for u, r in per_tool.items() if r and r.get(key) is not None}
    v = {u: r[key] for u, r in rows.items()}
    worst = max(v, key=v.get)
    out = dict(tools=len(v), mean=float(np.mean(list(v.values()))), sd=float(np.std(list(v.values()))),
               worst=worst, worst_value=v[worst], queries=int(sum(r.get("n", 0) for r in rows.values())))
    if key == "mae_s":
        out["group_rmse_s"] = float(math.sqrt(np.mean([r["mse_s2"] for r in rows.values()])))
        if len(rows) >= 3:
            life, bias = np.array([r["life_s"] for r in rows.values()]), np.array([r["bias_s"] for r in rows.values()])
            out["bias_against_life_slope"] = float(np.polyfit(life, bias, 1)[0])
            out["bias_against_life_r"] = float(np.corrcoef(life, bias)[0, 1])
    return out


def paired(a, b, key="mae_s"):
    """Difference a - b per tool with WP09's bootstrap (2,000 resamples of tools, seed 0). Same tools and queries only."""
    if set(a) != set(b):
        raise ValueError(f"different tools: {sorted(set(a) ^ set(b))}")
    if any((a[u]["n"], a[u]["life_s"]) != (b[u]["n"], b[u]["life_s"]) for u in a if "n" in a[u] and "n" in b[u]):
        raise ValueError("the two forecasts were scored on different queries")
    tools = sorted(a)
    d = [a[u][key] - b[u][key] for u in tools]
    return dict(boot(d), per_tool=dict(zip(tools, d)), relative=float(np.mean(d) / np.mean([b[u][key] for u in tools])))


def wear(p, truth, target=0):
    """Wear error in um at pass ends, for one tool."""
    rows = [(p["wear"][i][target], truth[e]) for i, e in enumerate(p["events"]) if truth.get(e) is not None]
    if not rows:
        return None
    a, y = np.array(rows, float).T
    out = dict(n=len(y), mae_um=float(np.mean(abs(a - y))), rmse_um=float(np.sqrt(np.mean((a - y) ** 2))),
               bias_um=float(np.mean(a - y)))
    if len(y) >= 3 and y.std() > 0:
        out["r2"] = float(1 - np.sum((a - y) ** 2) / np.sum((y - y.mean()) ** 2))
    return out


def classes(p, truth):
    """Sharp or used: balanced accuracy, Brier score and log loss of P(used)."""
    rows = [(p["used"][i][1], truth[e]) for i, e in enumerate(p["events"]) if e in truth]
    if not rows:
        return None
    q, y = np.array(rows, float).T
    call = q >= 0.5
    parts = [np.mean(call[y == c] == c) for c in (0, 1) if (y == c).any()]
    q = q.clip(1e-12, 1 - 1e-12)
    return dict(n=len(y), balanced_accuracy=float(np.mean(parts)), brier=float(np.mean((q - y) ** 2)),
                log_loss=float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))))


LIMITS = dict(accuracy_gain=0.03, robustness_gain=0.05, robustness_margin_s=10, flag_natural=0.02, flag_near_end=0.05)


def gate(candidate, parent, kind="accuracy", limits=LIMITS):
    """Guide 12.3 screens. candidate and parent: {tool: scores}. A practical screen, not a significance test."""
    d = paired(candidate, parent)
    out = dict(relative_mae=d["relative"], ci95_s=d["ci95_s"], improved=d["improved"], tools=d["tools"])
    out["flag_natural_worse"] = d["relative"] > limits["flag_natural"]
    both = [u for u in candidate if candidate[u].get("near_over_s") is not None and parent[u].get("near_over_s") is not None]
    if both:
        a, b = (np.mean([x[u]["near_over_s"] for u in both]) for x in (candidate, parent))
        out["near_over_change"] = float((a - b) / b) if b > 0 else None
        out["flag_near_end"] = bool(b > 0 and (a - b) / b > limits["flag_near_end"])
    if kind == "accuracy":
        out["passes"] = d["relative"] <= -limits["accuracy_gain"]
    return out
