"""Wear, state and condition as stored in the records, against the measured readings (handbook 7.8 to 7.10, 12.4 factor B)."""
import numpy as np


def passes(r, truth):
    """Rows of one tool that have a reading: positions, readings. truth: {pass event: um}."""
    name = lambda e: str(e).split("/")[0]  # noqa: E731
    by_pass = {name(e): v for e, v in truth.items()}
    at = np.array([i for i, e in enumerate(r["events"]) if name(e) in by_pass], int)
    return at, np.array([by_pass[name(r["events"][i])] for i in at], float)


def wear(r, truth, key="wear"):
    """Error of the current wear at pass ends, before the photo of that pass has arrived."""
    at, y = passes(r, truth)
    if key not in r or not len(at):
        return None
    e = np.asarray(r[key], float)[at] - y
    return dict(n=len(y), mae_um=float(abs(e).mean()), bias_um=float(e.mean()), rmse_um=float(np.sqrt((e**2).mean())))


def ahead(r, truth, steps=1):
    """The next reading at the same position, predicted now from level, position and rate; beside it the same position's last
    reading carried forward (steps = 1 is the next visit). Only readings the model could not have seen yet are predicted. A
    network without the progression part predicts its present wear, read from the states, for the next visit too."""
    at, y = passes(r, truth)
    if not len(at) or ("mean_rate" not in r and "state_wear" not in r):
        return None
    if "mean_rate" not in r:
        r = dict(r, wear=np.asarray(r["state_wear"], float), mean_rate=np.zeros(len(r["events"])))
    rows, last = [], {}
    for n, (i, v) in enumerate(zip(at, y)):
        b = int(r["block"][i])
        later = [m for m in range(n + 1, len(at)) if r["block"][at[m]] == b][steps - 1: steps]
        if b and later:
            j, future = at[later[0]], y[later[0]]
            gap = (r["tau_s"][j] - r["tau_s"][i]) / 100
            guess = float(r["wear"][i] + r["mean_rate"][i] * gap)
            rows.append((guess - future, last.get(b, np.nan) - future, future - v, float(r["mean_rate"][i]) * gap))
        last[b] = v
    if not rows:
        return None
    e = np.array(rows, float)
    both = np.isfinite(e[:, 1])
    return dict(n=len(e), mae_um=float(abs(e[:, 0]).mean()), change_mae_um=float(abs(e[:, 3] - e[:, 2]).mean()), no_change_mae_um=float(abs(e[:, 2]).mean()),
                carried_n=int(both.sum()), carried_mae_um=float(abs(e[both, 1]).mean()) if both.any() else None)


def classes(r, truth):
    """P(no longer sharp) from the state posterior against the publisher's classes, which follow the wear reading."""
    at, y = passes(r, truth)
    if not len(at):
        return None
    p = np.clip(np.asarray(r["used"], float)[at], 1e-12, 1 - 1e-12)
    parts = [np.mean((p[y == c] >= 0.5) == c) for c in (0, 1) if (y == c).any()]
    return dict(n=len(y), used=int(y.sum()), balanced_accuracy=float(np.mean(parts)), brier=float(np.mean((p - y) ** 2)),
                log_loss=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))))


def occupancy(r):
    """Share of cutting-time queries in each state, and how much of the posterior sits in the outermost speeds."""
    out = dict(states=r["gamma"].mean(0).tolist())
    if r["node"].shape[1] > 1:
        out.update(outer_speed=float(r["node"][:, [0, -1]].sum(1).max()), speed_mean=float(r["speed_mean"][-1]), speed_sd=float(np.sqrt(r["speed_var"][-1])))
    return out
