"""Error under outages and damage, always next to the undisturbed error (guide 12.2)."""
import numpy as np

from evaluation.metrics import LIMITS

NATURAL = "physical/natural"


def group(view):
    """natural, subset, empty, block or delay, with the policy in front."""
    policy, rest = view.split("/", 1)
    return f"{policy}/{rest.split('/')[0]}"


def table(per_view):
    """per_view: {view: {tool: scores}}. Means over views inside a tool first, then over tools."""
    natural = per_view[NATURAL]
    out = {}
    for g in sorted({group(v) for v in per_view}):
        views = [v for v in per_view if group(v) == g]
        tools = [u for u in natural if all(per_view[v].get(u) for v in views)]
        row = {k: float(np.mean([np.mean([per_view[v][u][k] for v in views]) for u in tools]))
               for k in ("mae_s", "coverage90", "width_s", "interval_score_s")}
        rise = [np.mean([per_view[v][u]["mae_s"] for v in views]) - natural[u]["mae_s"] for u in tools]
        out[g] = dict(row, views=len(views), tools=len(tools), rise_mae_s=float(np.mean(rise)), worst_rise_s=float(np.max(rise)))
    return out


def degradation(per_view):
    """Mean positive rise in error over all outage views, per tool and overall."""
    natural = per_view[NATURAL]
    rise = {u: float(np.mean([max(0.0, per_view[v][u]["mae_s"] - natural[u]["mae_s"]) for v in per_view if "natural" not in v]))
            for u in natural}
    return dict(per_tool=rise, mean_s=float(np.mean(list(rise.values()))))


def gate(candidate, parent, limits=LIMITS):
    """5% less degradation; where the parent hardly degrades, an absolute margin of 10 s is used instead."""
    a, b = degradation(candidate)["mean_s"], degradation(parent)["mean_s"]
    margin_s = limits["robustness_margin_s"]
    enough = a <= (1 - limits["robustness_gain"]) * b if b >= margin_s else a <= b - margin_s
    return dict(candidate_s=a, parent_s=b, passes=bool(enough))
