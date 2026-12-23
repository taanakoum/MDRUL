"""Replacement policies replayed on recorded tools (guide 14). Costs are assumptions in arbitrary units, not plant data."""
import numpy as np

from evaluation.metrics import mixture

RATIOS = (2, 5, 10, 20)  # cost of an unplanned end of life relative to a planned replacement


def replace_at(p, policy, ratio, mean_life=None, wear_limit=None):
    """Index of the first forecast at which the policy replaces the tool, or None. Uses only what is known at that time."""
    m, tau = mixture(p), np.array(p["tau_s"])
    if policy == "fixed_age":
        on = tau >= mean_life
    elif policy == "mean":
        on = np.array(p["mean"]) <= 300
    elif policy == "quantile":  # the best quantile when an unplanned end costs `ratio` times a planned one
        on = m.quantile(1 / (1 + ratio)) <= 300
    elif policy == "risk":
        on = m.cdf(300.0) >= 1 / ratio
    elif policy == "wear":
        on = np.array([w[0] for w in p["wear"]]) >= wear_limit
    else:
        raise ValueError(f"unknown policy {policy}")
    return int(np.argmax(on)) if on.any() else None


def outcome(p, index, end, ratio):
    """What happened to one tool. It ends at its first replacement; the time until the next forecast is still used."""
    tau = np.array(p["tau_s"])
    if index is not None and tau[index] < end:
        return dict(cost=1.0, used=float(tau[index] / end), missed=False, lead_s=float(end - tau[index]))
    return dict(cost=float(ratio), used=1.0, missed=True, lead_s=None)


def compare(records, ends, mean_life, wear_limit=100.0):
    """records: {tool: forecast record}; ends: {tool: true end}. mean_life comes from the training tools of each tool."""
    policies = ["fixed_age", "mean", "quantile", "risk"] + (["wear"] if all("wear" in p for p in records.values()) else [])
    out = {}
    for ratio in RATIOS:
        for policy in policies:
            rows = [outcome(p, replace_at(p, policy, ratio, mean_life[u], wear_limit), ends[u], ratio) for u, p in records.items()]
            lead = [r["lead_s"] for r in rows if r["lead_s"] is not None]
            used = sum(r["used"] * ends[u] for r, u in zip(rows, records))
            out[f"{policy}/{ratio}"] = dict(cost_per_tool=float(np.mean([r["cost"] for r in rows])),
                                            cost_per_hour_cut=float(sum(r["cost"] for r in rows) / used * 3600),
                                            life_used=float(np.mean([r["used"] for r in rows])),
                                            missed=int(sum(r["missed"] for r in rows)), tools=len(rows),
                                            median_lead_s=float(np.median(lead)) if lead else None)
    return out


def abstention(records, truth, share=None):
    """Error of the forecasts that are kept when the least certain ones are withheld (risk against coverage)."""
    share = np.linspace(0.1, 1, 10) if share is None else share
    out = []
    for c in share:
        per_tool = []
        for u, p in records.items():
            keep = [i for i, e in enumerate(p["events"]) if truth.get(e)]
            doubt = np.log(np.array(p["hi"])[keep] / np.array(p["lo"])[keep])
            error = abs(np.array(p["mean"])[keep] - np.array([truth[p["events"][i]] for i in keep]))
            order = np.argsort(doubt, kind="stable")[: max(1, int(np.ceil(c * len(keep))))]
            per_tool.append(error[order].mean())
        out.append(dict(kept=float(c), mae_s=float(np.mean(per_tool))))
    return out
