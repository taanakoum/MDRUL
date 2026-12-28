"""Does it matter where the published forecast and the first crossing of simulated wear disagree? (V3 handbook 8.10; stored forecasts, inner roles only)

  skill   Brier score of the simulated risk at 100, 300 and 600 s against the same score of cutting time alone, every tool once. The agreement arm may use
          only horizons with a positive skill (`s_agreement*`, weight 0.01 in P8b); where none has one, no arm is eligible, and that is the result.
  worth   whether |risk published - risk simulated| tells which forecasts will be far off, beyond what the entropy of the states and the width of the 90%
          interval tell already. A logistic model learns from all tools but one and is judged on that one; the arms of the question are the two old
          numbers alone, and the two with the three distances. "Far off" is the worst quarter: the limit is set on the learning tools.

Where the endpoint is an interval there is no error in seconds; there "far off" is the worst quarter by likelihood.

    python -B -m v3.evaluation.disagreement full [more arms] [--seeds 0 1 2] [--folds 0 1]"""
import json
import sys

import data.source  # noqa: F401
import numpy as np
import torch

from objectives.survival import EXACT
from v3.evaluation import compare, limits, records
from v3.training import arms, cohorts, tasks
from v3.training.keys import code
from v21.evaluation.records import Remaining, lifetime

HORIZONS_S, SHARE = (100.0, 300.0, 600.0), 0.25
OLD, NEW = ("entropy", "log_width"), tuple(f"apart{h:g}" for h in HORIZONS_S)


def risks(rec):
    """{law: [Q, 3] chance of the endpoint within each horizon} for the published law, the simulated crossing and cutting time alone."""
    n, at = len(rec["tau_s"]), torch.tensor(HORIZONS_S, dtype=torch.float64)
    alone = Remaining(*(torch.from_numpy(np.asarray(rec[k], float)) for k in ("alone_mu", "alone_sd", "tau_s")))
    return dict(published=records.law(rec).cdf(at.expand(n, -1)).numpy(), simulated=records.law(rec, "S").cdf(at.expand(n, -1)).numpy(), age=1 - alone.sf(at.expand(n, -1)).numpy())


def of_tool(rec, y, end=None):
    """The forecasts of one tool that count: risks, what came, and how far off each one was. y: {event: remaining seconds}, or `limits.Limits` with `end`."""
    tau, at = np.asarray(rec["tau_s"], float), np.array([str(e) in y for e in rec["events"]], bool)
    if end is not None:
        at &= limits.sides(end, tau)[0]
    at = np.flatnonzero(at)
    if "s_log_mass" not in rec or not len(at):
        return None
    r = {k: v[at] for k, v in risks(rec).items()}
    if end is None:
        left = np.array([y[str(rec["events"][i])] for i in at], float)
        hit, told = left[:, None] <= np.array(HORIZONS_S), np.ones((len(at), 3), bool)
        far = abs(np.asarray(rec["mean_s"], float)[at] - left)
    else:
        kind, exact, lower, upper = end
        first, last = ((exact, exact) if kind == EXACT else (lower, upper))
        hit = last <= tau[at][:, None] + np.array(HORIZONS_S)
        told = hit | (first >= tau[at][:, None] + np.array(HORIZONS_S))
        now = torch.from_numpy(tau[at])
        far = lifetime(rec)[torch.from_numpy(at)].nll(torch.full((len(at),), int(kind)), exact - now, lower - now, upper - now).numpy()
    g, q = np.asarray(rec["gamma"], float)[at], np.asarray(rec["quantiles_s"], float)[at]
    return dict(hit=hit, told=told, far=far, entropy=-(g * np.log(np.maximum(g, 1e-300))).sum(1), log_width=np.log(np.maximum(q[:, -1] - q[:, 0], 1.0)),
                **{n: abs(r["published"] - r["simulated"])[:, j] for j, n in enumerate(NEW)}, **{f"risk_{k}": v for k, v in r.items()})


def skill(tools):
    """{horizon: Brier score of each risk, skill against age}, tool-balanced over the tools for which the outcome at the horizon is known."""
    out = {}
    for j, h in enumerate(HORIZONS_S):
        score = {k: [float(((t[f"risk_{k}"][:, j] - t["hit"][:, j]) ** 2)[t["told"][:, j]].mean()) for t in tools.values() if t["told"][:, j].any()]
                 for k in ("published", "simulated", "age")}
        if score["age"]:
            m = {k: float(np.mean(v)) for k, v in score.items()}
            out[f"{h:g}"] = dict(m, tools=len(score["age"]), skill=1 - m["simulated"] / m["age"] if m["age"] else None,
                                 wins=int(sum(a < b for a, b in zip(score["simulated"], score["age"]))))
    return out


def eligible(table):
    """(horizons with a positive skill, the registered arm with exactly those, or None)."""
    good = tuple(h for h in HORIZONS_S if (table.get(f"{h:g}") or {}).get("skill") is not None and table[f"{h:g}"]["skill"] > 0)
    for name in arms.load():
        how = arms.configure(name)[1]
        if good and how.weights.agreement and tuple(how.agree_at) == good and cohorts.of(name) == (cohorts.MAIN, "released"):
            return good, name
    return good, None


def worth(tools):
    """{tool: held-out log loss and ranking of the two logistic models}, or an empty dict where no model can be learned."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    out, names = {}, sorted(tools)
    for u in names:
        rest = [v for v in names if v != u]
        if len(rest) < 2:
            continue
        weight = np.concatenate([np.full(len(tools[v]["far"]), 1 / len(tools[v]["far"])) for v in rest])
        far = np.concatenate([tools[v]["far"] for v in rest])
        order = np.argsort(far)
        limit = far[order][np.searchsorted(np.cumsum(weight[order]), (1 - SHARE) * weight.sum())]
        y, mine, row = far >= limit, tools[u]["far"] >= limit, {}
        if y.all() or not y.any():
            continue
        for name, columns in (("old", OLD), ("both", OLD + NEW), ("new", NEW)):
            x = np.concatenate([np.stack([tools[v][c] for c in columns], 1) for v in rest])
            m = np.average(x, axis=0, weights=weight)
            s = np.sqrt(np.average((x - m) ** 2, axis=0, weights=weight)) + 1e-9
            p = LogisticRegression(C=1.0).fit((x - m) / s, y, sample_weight=weight * len(y) / weight.sum()).predict_proba((np.stack([tools[u][c] for c in columns], 1) - m) / s)[:, 1]
            p = p.clip(1e-6, 1 - 1e-6)
            row[name] = dict(log_loss=float(-np.where(mine, np.log(p), np.log1p(-p)).mean()), auc=float(roc_auc_score(mine, p)) if 0 < mine.sum() < len(mine) else None)
        out[u] = dict(row, far=float(mine.mean()), gain=row["old"]["log_loss"] - row["both"]["log_loss"])
    return out


def summary(tools):
    table, each = skill(tools), worth(tools)
    good, arm = eligible(table)
    gains = [r["gain"] for r in each.values()]
    return dict(tools=len(tools), skill=table, eligible_horizons=list(good), eligible_arm=arm, worth=each,
                gain=dict(mean=float(np.mean(gains)), wins=int(np.sum(np.array(gains) > 0)), tools=len(gains), worst=float(min(gains))) if gains else None,
                apart={n: float(np.mean([t[n].mean() for t in tools.values()])) for n in NEW})


def joined(stored, y, ends):
    """{tool: columns} over all runs; a tool that several runs forecast is one tool with all of its forecasts."""
    pool = {}
    for rows in stored:
        for (u, view), rec in rows.items():
            got = of_tool(rec, y, ends[u] if isinstance(y, limits.Limits) else None) if view == "natural" and u in ends else None
            if got:
                pool.setdefault(u, []).append(got)
    return {u: {k: np.concatenate([g[k] for g in v]) for k in v[0]} for u, v in sorted(pool.items())}


def run(arm, seeds=(0,), folds=None, root=None):
    cohort, root = cohorts.of(arm), tasks.home() if root is None else root
    folds, rotations = list(folds or cohorts.FOLDS[cohort[0]]), cohorts.ROTATIONS[cohort[0]]["inner"]
    stored = [rows for s in seeds for part in compare.load(arm, folds, rotations, s, root).values() for rows in part]
    y, _, _, ends = compare.truth(f"disagreement of {arm} with simulated wear, inner roles of folds {folds}, seeds {list(seeds)}", cohort=cohort)
    tools = joined(stored, y, ends)
    if not tools:
        raise SystemExit(f"{arm} stored no simulated crossings")
    out = dict(arm=arm, cohort=cohort, folds=folds, seeds=list(seeds), code=code(), **summary(tools))
    path = root / "scores" / f"disagreement-{arm}-s{'_'.join(map(str, seeds))}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf8")
    return out


def lines(out):
    yield f"{out['arm']}: {out['tools']} tools"
    for h, r in out["skill"].items():
        yield f"  within {h} s, Brier: published {r['published']:.3f}, simulated {r['simulated']:.3f}, age {r['age']:.3f}; simulated better than age on {r['wins']} of {r['tools']}"
    yield f"  horizons where simulated wear has skill: {out['eligible_horizons'] or 'none'}; eligible arm: {out['eligible_arm'] or 'none'}"
    if out["gain"]:
        g = out["gain"]
        yield f"  far-off forecasts, held-out log loss saved by the distances: {g['mean']:+.4f}, better on {g['wins']} of {g['tools']} tools, worst {g['worst']:+.4f}"


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(prog="v3.evaluation.disagreement")
    p.add_argument("arms", nargs="+")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--folds", type=int, nargs="+")
    a = p.parse_args(argv)
    for arm in a.arms:
        print("\n".join(lines(run(arm, tuple(a.seeds), a.folds))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
