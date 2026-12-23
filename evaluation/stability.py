"""Where forecast jumps come from, and the filters that smooth them (guide 9.1, 9.2)."""
import numpy as np
from scipy.optimize import minimize_scalar

GAINS = np.round(np.arange(0.05, 1.0001, 0.05), 2)


def countdown(mean, tau, gain):
    """The constant-gain filter of HMM-model (`rca_analysis/a1rw_posthoc.py::f_alpha`): count down with elapsed time, then
    move towards the new forecast. Starts at the tool's first forecast."""
    out = np.array(mean, float)
    for i in range(1, len(out)):
        expected = max(0.0, out[i - 1] - (tau[i] - tau[i - 1]))
        out[i] = expected + gain * (mean[i] - expected)
    return out


def _error(rows, gain):
    return float(np.mean([np.mean(abs(countdown(p["mean"], p["tau_s"], gain)[keep] - y)) for p, keep, y in rows]))


def _rows(pool_results, view="physical/natural"):
    """The filter runs over every forecast of a tool; only those with a true value are scored."""
    rows = []
    for r in pool_results:
        for views in r["predictions"].values():
            p = views[view]
            keep = np.array([v is not None and v > 0 for v in p["y"]])
            if keep.any():
                rows.append((p, keep, np.array([v for v in p["y"] if v is not None and v > 0], float)))
    return rows


def filter_existing_m3(inner_results):
    """The gain rule of HMM-model: best equal-tool error on inner forecasts over a grid of 0.05."""
    rows = _rows(inner_results)
    errors = [_error(rows, g) for g in GAINS]
    return dict(gain=float(GAINS[int(np.argmin(errors))]), inner_mae_s=min(errors), raw_mae_s=_error(rows, 1.0))


def countdown_benchmark(inner_results):
    """The guide's variant: the same recursion, with a continuous gain K = sigmoid(k)."""
    rows = _rows(inner_results)
    r = minimize_scalar(lambda k: _error(rows, 1 / (1 + np.exp(-k))), bounds=(-6, 6), method="bounded")
    return dict(gain=float(1 / (1 + np.exp(-r.x))), inner_mae_s=float(r.fun))


def filtered(p, gain):
    """The record with its point forecast filtered. The distribution is unchanged and stays labelled as unfiltered."""
    return {**p, "mean": countdown(p["mean"], p["tau_s"], gain).tolist(), "point": f"filtered with gain {gain:g}"}


def revision(p):
    """Change between consecutive forecasts, split into state reweighting and change within experts. The two add up to it."""
    w, m = np.array(p["gamma"]), 100 * np.exp(np.array(p["mu"]) + np.array(p["sd"]) ** 2 / 2)
    state = ((w[1:] - w[:-1]) * m[:-1]).sum(-1)
    expert = (w[1:] * (m[1:] - m[:-1])).sum(-1)
    return dict(state=state, expert=expert, total=np.diff(p["mean"]))


def jitter(p, mean=None):
    """Movement of the predicted end of life between forecasts. Read it together with accuracy: a constant is smooth too."""
    end = np.array(p["tau_s"]) + np.array(p["mean"] if mean is None else mean)
    if len(end) < 2:
        return None
    d, r = np.diff(end), np.diff(np.array(p["mean"] if mean is None else mean))
    return dict(median_s=float(np.median(abs(d))), p90_s=float(np.quantile(abs(d), 0.9)), rising=float(np.mean(r > 0)))
