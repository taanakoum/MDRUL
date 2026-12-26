"""Scores of stored forecasts: per tool first, then the plain mean over tools (handbook 12.2, 12.6)."""
import data.source  # noqa: F401
import numpy as np
import torch

from evaluation import metrics, stability
from v21.evaluation.records import lifetime

NEAR_S, HORIZONS_S, ALPHA = 600.0, (100.0, 300.0, 600.0), 0.1


def interval_score(lo, hi, y, alpha=ALPHA):
    return (hi - lo) + 2 / alpha * np.maximum(lo - y, 0) + 2 / alpha * np.maximum(y - hi, 0)


QUANTILES = (0.05, 0.2, 0.5, 0.95)


def summed_up(r):
    """(mean [N], quantiles [N, 4]) of every forecast of one record: those that `prepared` left there, or computed now."""
    if "quantiles_s" in r:
        return r["mean_s"], r["quantiles_s"]
    life = lifetime(r)
    return life.mean().numpy(), life.quantile(list(QUANTILES)).numpy()


def prepared(rows):
    """The same records with means and quantiles, computed for all views at once: the search for a quantile costs the same
    number of steps for one forecast as for thousands."""
    alike, out = {}, dict(rows)
    for key, r in rows.items():
        if "quantiles_s" in r:  # written with the forecast
            continue
        parts = tuple(k for k in ("log_weight", "mu", "sd", "eta", "log_hazard", "age_mu", "age_sd", "tau_s") if k in r)
        alike.setdefault((parts, *(r[k].shape[1:] for k in parts), tuple(np.ravel(r.get("edges", ())))), []).append(key)
    for (parts, *_), names in alike.items():
        joined = {k: np.concatenate([rows[n][k] for n in names]) for k in parts}
        if "edges" in rows[names[0]]:
            joined["edges"] = rows[names[0]]["edges"]
        mean, q = summed_up(joined)
        cuts = np.cumsum([len(rows[n]["tau_s"]) for n in names])[:-1]
        for n, a, b in zip(names, np.split(mean, cuts), np.split(q, cuts)):
            out[n] = dict(rows[n], mean_s=a, quantiles_s=b)
    return out


def points(r):
    """Mean, median and the 20% action quantile of every forecast of one record."""
    mean, q = summed_up(r)
    return dict(mean=mean, median=q[:, 2], action=q[:, 1])


def tool(r, y, point=None):
    """All scores of one tool under one view. y: {event: remaining seconds}; point: another series scored as the point
    forecast (a filtered mean); the distribution keeps its own scores."""
    keep = np.array([y.get(e) is not None and y[e] > 0 for e in r["events"]])
    if not keep.any():
        return None
    t = np.array([y[e] for e in r["events"][keep]], float)
    life, (mean, quantiles), near = lifetime(r)[torch.from_numpy(keep)], summed_up(r), t <= NEAR_S
    m = (mean if point is None else np.asarray(point, float))[keep]
    e, over = m - t, np.maximum(m - t, 0)
    target = torch.from_numpy(t)
    lo, _, mid, hi = quantiles[keep].T
    out = dict(n=len(t), life_s=float(np.mean(r["tau_s"][keep] + t)), mae_s=float(abs(e).mean()), mse_s2=float((e**2).mean()), bias_s=float(e.mean()),
               median_mae_s=float(abs(mid - t).mean()), nll=float(-life.log_pdf(target).mean()), crps_s=float(life.crps(target).mean()),
               coverage90=float(((t >= lo) & (t <= hi)).mean()), width90_s=float((hi - lo).mean()), interval_score_s=float(interval_score(lo, hi, t).mean()),
               below90=float((t < lo).mean()), above90=float((t > hi).mean()))
    risk = 1 - life.sf(torch.tensor(HORIZONS_S, dtype=torch.float64).expand(len(t), 3)).numpy()
    for j, h in enumerate(HORIZONS_S):
        hit = t <= h
        out[f"brier{h:g}"], out[f"hits{h:g}"] = float(((risk[:, j] - hit) ** 2).mean()), int(hit.sum())
    if near.any():
        out.update(near_n=int(near.sum()), near_mae_s=float(abs(e[near]).mean()), near_over_s=float(over[near].mean()), near_over_p90_s=float(np.quantile(over[near], 0.9)),
                   near_bias_s=float(e[near].mean()), near_median_over_s=float(np.maximum(mid - t, 0)[near].mean()))
    j = stability.jitter(dict(tau_s=r["tau_s"]), mean if point is None else point)
    if j:
        out.update(end_shift_p50_s=j["median_s"], end_shift_p90_s=j["p90_s"], upward_share=j["rising"])
    return out


def by_tool(runs, y, view="natural", series=None):
    """{tool: scores}, averaged over the roles that validated it. runs: [{(tool, view): record}]; series(run index, tool,
    record): another point forecast."""
    rows = {}
    for k, r in enumerate(runs):
        for (u, v), rec in r.items():
            if v == view:
                got = tool(rec, y, None if series is None else series(k, u, rec))
                if got:
                    rows.setdefault(u, []).append(got)
    return {u: {k: float(np.mean([r[k] for r in v if k in r])) for k in v[0]} for u, v in rows.items()}


def held_out_gains(runs, y):
    """{(run index, tool): gain of the registered M3 filter}, chosen on the other validation tools of the same fold."""
    pool = {}
    for k, r in enumerate(runs):
        for (u, v), rec in r.items():
            if v == "natural":
                p = dict(events=rec["events"].tolist(), tau_s=rec["tau_s"].tolist(), mean=points(rec)["mean"].tolist(), y=[y.get(e) for e in rec["events"]])
                pool[k, u] = dict(predictions={u: {"physical/natural": p}})
    return {(k, u): stability.filter_existing_m3([p for (_, w), p in pool.items() if w != u])["gain"] for k, u in pool} if len({u for _, u in pool}) > 1 else {}


def filtered(gains):
    return lambda k, u, rec: stability.countdown(points(rec)["mean"], rec["tau_s"], gains[k, u])


def arm(folds, y):
    """{fold: [stored rows of its roles]} -> raw and filtered scores per tool on the undamaged view, and per damaged view."""
    raw, smooth, views = [], [], {}
    for runs in folds.values():
        gains = held_out_gains(runs, y)
        raw.append(by_tool(runs, y))
        if gains:
            smooth.append(by_tool(runs, y, series=filtered(gains)))
        for v in sorted({v for r in runs for _, v in r} - {"natural"}):
            views.setdefault(v, []).append(by_tool(runs, y, v))
    return dict(raw=pool(raw), filtered=pool(smooth), views={v: pool(rows) for v, rows in views.items()})


def pool(rows):
    """A tool judged in several outer folds counts once."""
    out = {}
    for r in rows:
        for u, s in r.items():
            out.setdefault(u, []).append(s)
    return {u: {k: float(np.mean([s[k] for s in v if k in s])) for k in v[0]} for u, v in sorted(out.items())}


def summary(per_tool, keys=("mae_s", "median_mae_s", "nll", "crps_s", "interval_score_s", "coverage90", "width90_s", "near_over_s", "end_shift_p90_s")):
    out = metrics.summary(per_tool)
    return dict(out, **{k: float(np.mean([r[k] for r in per_tool.values() if k in r])) for k in keys})


paired = metrics.paired
