"""When and why a forecast changes (handbook 9.1, 9.2, 9.7, 16.6.5; experiment V21-N5).

Everything is computed from stored records: consecutive pass ends of one tool, what was new between them, and, for the
diagnostics that need it, the outcome."""
import numpy as np
import torch

from v21.evaluation.records import lifetime

HORIZONS_S, RISK_BINS = (100.0, 300.0, 600.0), (0.0, 0.1, 0.5, 1.0)


def moments(r, macro=True):
    """(weights, means) of the forecast's parts after the time-band adjustment: four states, or all speeds x states."""
    log_w, m, _ = lifetime(r).component_moments()
    w, m = log_w.exp().numpy(), m.numpy()
    states = r["gamma"].shape[1] if "gamma" in r and w.shape[1] % r["gamma"].shape[1] == 0 else 0
    if not macro or not states:
        return w, m
    w, m = w.reshape(len(w), -1, states), m.reshape(len(m), -1, states)
    total = w.sum(1)
    return total, (w * m).sum(1) / np.maximum(total, 1e-300)


def split(r, macro=True):
    """Every change of the mean as change of weights plus change inside the parts. An accounting identity: the two add up."""
    w, m = moments(r, macro)
    weights, inside = ((w[1:] - w[:-1]) * m[:-1]).sum(-1), (w[1:] * (m[1:] - m[:-1])).sum(-1)
    total = np.diff((w * m).sum(-1))
    if not np.allclose(weights + inside, total, atol=1e-6 * max(1.0, abs(total).max(initial=0)), rtol=0):
        raise ArithmeticError("the parts of a revision do not add up")
    return dict(weights=weights, inside=inside, total=total)


def news(r):
    """Per step between forecasts: was there a new direct measurement (force or photo), and how much of cutting time passed."""
    return r["new"][1:, :2].any(1), np.diff(r["tau_s"])


def endpoint_steps(r, mean=None):
    """Change of the predicted end of life, E + forecast, per step."""
    return np.diff(r["tau_s"] + (lifetime(r).mean().numpy() if mean is None else np.asarray(mean, float)))


def stability(r, mean=None, informative=None):
    """Sizes of endpoint revisions, separately with and without a new measurement. informative: flags from another record of
    the same queries, for forecasts that do not store them."""
    step = endpoint_steps(r, mean)
    new = news(r)[0] if informative is None else informative
    out = dict(steps=len(step))
    for name, on in (("all", np.ones(len(step), bool)), ("quiet", ~new), ("news", new)):
        if on.any():
            out.update({f"{name}_n": int(on.sum()), f"{name}_p50_s": float(np.median(abs(step[on]))), f"{name}_p90_s": float(np.quantile(abs(step[on]), 0.9)),
                        f"{name}_up": float(np.mean(step[on] > 0))})
    if len(step) > 1:
        out["second_p50_s"] = float(np.median(abs(np.diff(step))))
    return out


def deadlines(r, y=None):
    """[steps, 3] probabilities of the same fixed deadlines D = previous time + 100, 300, 600 s, before and now, given
    survival to now (a retrospective condition: every scored query has a positive remaining life). y: {event: remaining s}."""
    life, t = lifetime(r), r["tau_s"]
    gap = torch.from_numpy(np.diff(t))[:, None]
    h = torch.tensor(HORIZONS_S, dtype=torch.float64).expand(len(gap), 3)
    old, new = life[torch.arange(len(gap))], life[torch.arange(1, len(gap) + 1)]
    alive = old.log_sf(gap)
    before = -torch.expm1(torch.minimum(old.log_sf(torch.maximum(h, gap)) - alive, torch.zeros(1, dtype=torch.float64)))
    now = 1 - new.sf((h - gap).clamp_min(0))
    out = dict(before=before.numpy(), now=now.numpy(), open=(h > gap).numpy(), supported=(alive > np.log(1e-6))[:, 0].numpy(), exposure=t[:-1])
    if y is not None:
        end = np.array([t[i] + y[e] if y.get(e) else np.nan for i, e in enumerate(r["events"])])[1:]
        out["hit"] = np.where(np.isfinite(end)[:, None], end[:, None] <= (t[:-1, None] + np.array(HORIZONS_S)), np.nan)
        out["scored"] = np.isfinite(end)
    return out


def sequence(rows):
    """Zero-drift and Brier diagnostics, averaged inside each tool first. rows: {tool: deadlines(...)}.

    For a forecast that uses all information correctly, the mean change is zero whatever the earlier probability was, and the
    gain in Brier score equals the mean squared change."""
    out = []
    for j, h in enumerate(HORIZONS_S):
        drift, gain, size, bins = [], [], [], {b: [] for b in range(len(RISK_BINS) - 1)}
        for r in rows.values():
            on = r["open"][:, j] & r["supported"] & r["scored"]
            if not on.any():
                continue
            a, b, hit = r["before"][on, j], r["now"][on, j], r["hit"][on, j]
            drift.append(np.mean(b - a)), gain.append(np.mean((hit - a) ** 2 - (hit - b) ** 2)), size.append(np.mean((b - a) ** 2))
            place = np.digitize(a, RISK_BINS[1:-1])
            for k in bins:
                if (place == k).any():
                    bins[k].append(np.mean((b - a)[place == k]))
        out.append(dict(horizon_s=h, tools=len(drift), drift=_mean(drift), drift_se=_se(drift), brier_gain=_mean(gain), squared_change=_mean(size),
                        excess=_mean(np.subtract(size, gain)), by_prior_risk=[dict(low=RISK_BINS[k], high=RISK_BINS[k + 1], tools=len(v), drift=_mean(v)) for k, v in bins.items()]))
    return out


def _mean(v):
    return float(np.mean(v)) if len(v) else None


def _se(v):
    return float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None


def warning(r, y, threshold, horizon=300.0):
    """First pass end at which P(end within `horizon`) exceeds the threshold, against the truth. y: {event: remaining s}."""
    life = lifetime(r)
    p = 1 - life.sf(torch.full((len(r["tau_s"]), 1), horizon, dtype=torch.float64))[:, 0].numpy()
    known = np.array([y.get(e, np.nan) if y.get(e) is not None else np.nan for e in r["events"]], float)
    on = np.isfinite(known) & (known > 0)
    alarm, left, t = p[on] > threshold, known[on], r["tau_s"][on]
    if not on.any():
        return None
    due = left <= horizon
    first = int(np.argmax(alarm)) if alarm.any() else None
    out = dict(opportunity=bool(due.any()), false_alarms=int((alarm & ~due).sum()), early_queries=int((~due).sum()), missed=bool(due.any() and not alarm[due].any()))
    if due.any():
        hits = np.flatnonzero(alarm & due)
        out["delay_s"] = float(t[hits[0]] - t[due][0]) if len(hits) else None
        out["lead_s"] = None if first is None else float(left[first])
    return out
