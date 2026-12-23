"""Interval scale, warning threshold and blend weight, fitted on inner out-of-fold forecasts only (guide 8.5, 9.4)."""
import numpy as np

import data.source  # noqa: F401
from evaluation.metrics import mixture, pick
from wp07_repair.warning import threshold

GRID = np.round(np.arange(0.5, 3.0001, 0.05), 2)


class Pool:
    """Inner validation forecasts of one outer fold. Refuses any tool that is not an outer-training tool."""

    def __init__(self, train, results, view="physical/natural"):
        self.train, self.rows = set(train), {}
        for r in results:
            if not str(r["role"]).startswith("inner"):
                raise ValueError(f"calibration may not read role {r['role']}")
            for u, views in r["predictions"].items():
                if u not in self.train:
                    raise ValueError(f"calibration may not read tool {u}: it is outside the outer-training tools")
                if u in r["fit_scope"] or u in r["monitor_scope"]:
                    raise ValueError(f"tool {u} was used to train the model that forecasts it")
                if u in self.rows:
                    raise ValueError(f"tool {u} appears twice")
                p, y = pick(views[view], dict(zip(views[view]["events"], views[view]["y"])))
                if len(y):
                    self.rows[u] = (p, y, r)
        if not self.rows:
            raise ValueError("no inner forecast has a true value")


def scaled(p, s):
    """Interval ends moved away from the median by a factor in log time."""
    c = np.log(np.array(p["median"], float))
    lo, hi = np.log(np.array(p["lo"], float)), np.log(np.array(p["hi"], float))
    return np.exp(c - s * (c - lo)), np.exp(c + s * (hi - c))


def interval_scale(pool, target=0.90):
    """Smallest scale whose coverage, averaged over tools, reaches the target. None if no scale does."""
    for s in GRID:
        cover = []
        for p, y, _ in pool.rows.values():
            lo, hi = scaled(p, s)
            cover.append(np.mean((y >= lo) & (y <= hi)))
        if np.mean(cover) >= target:
            return dict(scale=float(s), coverage=float(np.mean(cover)), tools=len(cover), reached=True)
    return dict(scale=None, coverage=float(np.mean(cover)), tools=len(cover), reached=False)


def warning_threshold(pool):
    """WP07's rule for the 300 s warning, on the forecast distribution's own risk."""
    rows = [dict(y=y, risk=mixture(p).cdf(300.0)) for p, y, _ in pool.rows.values()]
    rows = [r for r in rows if (r["y"] <= 300).any() and (r["y"] > 300).any()]
    return float(threshold(rows)) if rows else None


def blend_losses(pool, bases):
    """{tool: negative log density per grid weight}. bases: {role: lifetime model of that role's fit tools}."""
    g = np.round(np.arange(0, 1.0001, 0.05), 2)
    return g, {u: np.array([-mixture(p, bases[r["role"]], x).log_density(y).mean() for x in g])
               for u, (p, y, r) in pool.rows.items()}


def blend_weight(pool, bases):
    """Weight of the neural forecast against the age-only one. 0 means it added nothing.

    `held_out` is the honest estimate: each tool's loss at the weight chosen without that tool."""
    g, loss = blend_losses(pool, bases)
    tools = sorted(loss)
    total = np.mean([loss[u] for u in tools], 0)
    held = [loss[u][int(np.argmin(np.mean([loss[v] for v in tools if v != u], 0)))] for u in tools] if len(tools) > 1 else []
    return dict(g=float(g[int(np.argmin(total))]), nll=float(total.min()), nll_neural=float(total[-1]), nll_age_only=float(total[0]),
                held_out=float(np.mean(held)) if held else None, tools=len(tools))


def coverage(p, y, s=1.0):
    lo, hi = scaled(p, s)
    return float(np.mean((y >= lo) & (y <= hi)))
