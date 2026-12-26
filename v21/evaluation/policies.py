"""When would a policy replace the tool, and what would that have cost? (handbook 14, V21-Q1)

Costs are illustrative units: 1 for a planned replacement, `ratio` for an unplanned end. A policy decides at every pass end
from what was known then; the first replacement ends the record. Nothing here is a claim about a plant."""
import data.source  # noqa: F401
import numpy as np
import torch

from v21.evaluation.records import lifetime

RATIOS, HORIZON_S, LIMIT_UM = (2, 5, 10, 20), 300.0, 110.0
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.05), 2)


def best_age(lives, ratio, unused=0.0):
    """Replacement age with the lowest cost per lifecycle on the fit tools' lives: just before one of them, or never."""
    lives = np.sort(np.asarray(lives, float))
    options = [*(lives - 1e-6), np.inf]

    def cost(a):
        early = lives > a
        return np.where(early, 1 + unused * (lives - np.minimum(a, lives)) / lives.mean(), ratio).mean()
    return float(options[int(np.argmin([cost(a) for a in options]))])


def risk(r, horizon=HORIZON_S):
    """P(end within `horizon`), one number or one per forecast."""
    life = lifetime(r)
    h = torch.as_tensor(np.broadcast_to(np.asarray(horizon, float), (len(r["tau_s"]),)).copy(), dtype=torch.float64)[:, None]
    return 1 - life.sf(h)[:, 0].numpy()


def wishes(r, policy, ratio, lives, threshold=None, gap_s=97.0, measured=None, unused=0.0):
    """Per forecast: does the policy want a replacement now? lives: of the fit tools; measured: (last wear reading before each
    forecast, usual step to the next pass)."""
    tau, life = r["tau_s"], None if policy in ("age", "mean life") else lifetime(r)
    if policy == "age":
        return tau >= best_age(lives, ratio, unused)
    if policy == "mean life":
        return tau >= np.mean(lives)
    if policy == "mean forecast":
        return life.mean().numpy() <= HORIZON_S
    if policy == "20% quantile":
        return life.quantile([0.2])[:, 0].numpy() <= HORIZON_S
    if policy == "risk":
        return risk(r) >= 1 / ratio
    if policy == "tuned risk":
        return risk(r) >= threshold
    if policy == "next pass":
        return risk(r, gap_s) >= 1 / ratio
    if policy == "estimated wear":
        return r["wear"] + r["mean_rate"] * gap_s / 100 >= LIMIT_UM
    if policy == "measured wear":
        return measured[0] + measured[1] >= LIMIT_UM
    raise ValueError(policy)


POLICIES = ("age", "mean life", "mean forecast", "20% quantile", "risk", "tuned risk", "next pass", "estimated wear", "measured wear")


def outcome(tau, want, end, ratio, mean_life, lead=0, unused=0.0, known=True):
    """One lifecycle. lead 1: the replacement happens at the next pass end. known False: the tool was still good at `end`, the
    last thing known; a record without a replacement before that has an unknown cost, given as bounds."""
    first = np.flatnonzero(want)
    when = None
    if len(first):
        i = first[0] + lead
        when = tau[i] if i < len(tau) else np.inf  # no slot was recorded any more
    out = dict(warned_s=float(tau[first[0]]) if len(first) else None)
    if when is not None and when < end:
        left = float(end - when)
        cost = 1 + unused * left / mean_life
        return dict(out, cost=cost, low=cost, high=cost, used_s=float(when), used=float(when / end) if known else None, missed=False, lead_s=float(end - tau[first[0]]),
                    premature=bool(left > 2 * HORIZON_S), unused_s=left if known else None)
    if not known:
        return dict(out, cost=None, low=1.0, high=float(ratio), used_s=float(end), used=None, missed=None, lead_s=None, premature=False, unused_s=None)
    return dict(out, cost=float(ratio), low=float(ratio), high=float(ratio), used_s=float(end), used=1.0, missed=True, lead_s=None, premature=False, unused_s=0.0)


def table(rows):
    """{tool: outcome} -> numbers per lifecycle and per 1000 s of cutting."""
    known = [r for r in rows.values() if r["cost"] is not None]
    some = lambda k: [r[k] for r in known if r[k] is not None]  # noqa: E731
    mean = lambda v: float(np.mean(v)) if v else None  # noqa: E731
    return dict(tools=len(rows), unknown=len(rows) - len(known), cost=mean(some("cost")), cost_low=mean([r["low"] for r in rows.values()]), cost_high=mean([r["high"] for r in rows.values()]),
                cost_per_1000s=1000 * sum(some("cost")) / sum(some("used_s")) if known else None, used=mean(some("used")), missed=int(sum(some("missed"))),
                premature=int(sum(some("premature"))), lead_s=float(np.median(some("lead_s"))) if some("lead_s") else None, unused_s=mean(some("unused_s")))


def tuned(records, ends, ratio, means, lead=0, unused=0.0):
    """{tool: risk threshold with the lowest total cost on the other tools}; on ties the lowest one, which warns first."""
    cost = {u: np.array([outcome(r["tau_s"], risk(r) >= t, ends[u], ratio, means[u], lead, unused)["cost"] for t in THRESHOLDS]) for u, r in records.items()}
    return {u: float(THRESHOLDS[int(np.argmin(np.round(sum(c for v, c in cost.items() if v != u), 12)))]) for u in records}


def compare(records, ends, lives, ratios=RATIOS, leads=(0, 1), unused=(0.0, 1.0), measured=None, gap_s=97.0):
    """records {tool: forecast}; ends {tool: seconds}; lives {tool: lives of the fit tools of its role}. Outcomes enter only
    after each policy has decided, except for the threshold, which is tuned on the other tools."""
    out = {}
    means = {u: float(np.mean(v)) for u, v in lives.items()}
    for ratio in ratios:
        for lead in leads:
            for w in unused:
                cut = tuned(records, ends, ratio, means, lead, w) if len(records) > 1 else {}
                for p in POLICIES:
                    if p == "measured wear" and measured is None or p == "estimated wear" and any("wear" not in r for r in records.values()) or p == "tuned risk" and not cut:
                        continue
                    rows = {u: outcome(r["tau_s"], wishes(r, p, ratio, lives[u], cut.get(u), gap_s, None if measured is None else measured[u], w), ends[u], ratio, means[u], lead, w)
                            for u, r in records.items()}
                    out[p, ratio, lead, w] = dict(table(rows), per_tool={u: v["cost"] for u, v in rows.items()})
    return out


# ---- when to say "I do not know" -------------------------------------------------------------------------------------
def doubts(r, others=()):
    """{reason: number per forecast}, larger means less sure. Without a fresh measurement the distance is infinite.
    others: forecasts of the same events by other seeds."""
    lo, hi = lifetime(r).quantile([0.05, 0.95]).numpy().T
    out = {"interval width": np.log(hi / lo), "nothing": np.zeros(len(hi))}
    if "gamma" in r:
        g = np.clip(r["gamma"], 1e-300, 1)
        out["state entropy"] = -(g * np.log(g)).sum(-1)
    if "distance" in r:
        out["distance"] = np.where(np.isfinite(r["distance"]), r["distance"], np.inf)
    if "quality" in r:
        out["acquisition flags"] = 1 - np.nan_to_num(r["quality"], nan=0.0)
    if others:
        means = np.stack([lifetime(o).mean().numpy() for o in (r, *others)])
        out["disagreement"] = np.log(means).std(0)
    return out


def abstention(records, y, others=None, shares=np.linspace(0.1, 1, 10), keep=0.8):
    """{reason: curve of the error of the kept forecasts, and the result of a threshold set on the other tools}."""
    pool = {}
    for u, r in records.items():
        on = np.array([y.get(e) is not None and y[e] > 0 for e in r["events"]])
        truth = np.array([y[e] for e in r["events"][on]])
        error = abs(lifetime(r).mean().numpy()[on] - truth)
        for name, d in doubts(r, () if others is None else others[u]).items():
            pool.setdefault(name, {})[u] = d[on], error
    out = {}
    for name, rows in pool.items():
        curve = []
        for s in shares:
            each = [e[np.argsort(d, kind="stable")[: max(1, int(np.ceil(s * len(e) - 1e-9)))]].mean() for d, e in rows.values()]
            curve.append(dict(kept=float(s), mae_s=float(np.mean(each))))
        fixed = {}
        for u, (d, e) in rows.items():
            rest = [v for w, (v, _) in rows.items() if w != u]
            if rest:
                limit = float(np.median([np.quantile(v, keep, method="lower") for v in rest]))
                on = d <= limit
                fixed[u] = dict(kept=float(on.mean()), kept_mae_s=float(e[on].mean()) if on.any() else None, refused_mae_s=float(e[~on].mean()) if (~on).any() else None)
        area = float(np.mean([c["mae_s"] for c in curve]))
        out[name] = dict(curve=curve, area=area, threshold=fixed)
    return out
