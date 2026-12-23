"""Simple predictors every arm is compared with. Fitted on the same tools as the arm's final model."""
import data.source  # noqa: F401
import numpy as np
from wp02.probes import fit_probe

from models.prognostics import fit_lifetime
from objectives.survival import EXACT

RIDGE = ("usage_context", "usage_abs", "usage_rel")


def life(series, labels, tools, predict):
    """{control: {tool: {event: seconds}}} for constant, elapsed life, age-only lifetime model and three ridge probes."""
    y = {u: {str(e): labels.eligible[str(e)] for e in series[u].ids if str(e) in labels.eligible} for u in tools}
    constant = float(np.mean([np.mean(list(v.values())) for v in y.values()]))
    exact = all(labels.tails[u][0] == EXACT for u in tools)
    base = fit_lifetime([labels.tails[u] for u in tools])
    mean_life = float(np.mean([labels.tails[u][1] for u in tools])) if exact else float(base.remaining_mean(0.0))
    out = {k: {} for k in ("constant", "elapsed_life", "age_only")}
    out.update({f"ridge_{k}": {} for k in RIDGE})
    probes = {k: fit_probe({u: series[u] for u in tools}, y, k, 0.1) for k in RIDGE}
    for u in predict:
        s = series[u]
        ids = [str(e) for e in s.ids]
        out["constant"][u] = dict(zip(ids, np.full(len(ids), constant)))
        out["elapsed_life"][u] = dict(zip(ids, np.maximum(0, mean_life - s.tau)))
        out["age_only"][u] = dict(zip(ids, base.remaining_mean(s.tau)))
        for k, m in probes.items():
            out[f"ridge_{k}"][u] = dict(zip(ids, np.maximum(0, 100 * m.predict(s))))
    return out


def wear(series, labels, tools, predict):
    """Wear controls: a straight line in elapsed time, and ridge on descriptors."""
    truth = {u: {str(e): labels.wear[str(e)] / 100 for e in series[u].ids if str(e) in labels.wear} for u in tools}
    truth = {u: v for u, v in truth.items() if v}
    out = {"wear_constant": {}, "wear_ridge_usage_rel": {}, "wear_ridge_usage_context": {}}
    mean = float(np.mean([100 * np.mean(list(v.values())) for v in truth.values()]))
    probes = {k: fit_probe({u: series[u] for u in truth}, {u: {e: 100 * w for e, w in v.items()} for u, v in truth.items()},
                           k, 0.1) for k in ("usage_rel", "usage_context")}
    for u in predict:
        ids = [str(e) for e in series[u].ids]
        out["wear_constant"][u] = dict(zip(ids, np.full(len(ids), mean)))
        for k, m in probes.items():
            out[f"wear_ridge_{k}"][u] = dict(zip(ids, 100 * m.predict(series[u])))
    return out


def score(values, y, tau):
    """Per-tool numbers of one point control, in the same form as metrics.forecast."""
    ids = [e for e in values if y.get(e) is not None and y[e] > 0]
    t = np.array([y[e] for e in ids], float)
    e = np.array([values[i] for i in ids], float) - t
    near = t <= 600
    out = dict(n=len(t), mae_s=float(np.mean(abs(e))), mse_s2=float(np.mean(e**2)), bias_s=float(np.mean(e)),
               life_s=float(np.mean(np.array([tau[i] for i in ids]) + t)))
    if near.any():
        out.update(near_end_mae_s=float(np.mean(abs(e[near]))), near_over_s=float(np.maximum(e, 0)[near].mean()))
    return out
