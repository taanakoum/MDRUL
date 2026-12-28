"""What a network says about the tools of a dataset it has never seen (V3 handbook 13.1). Read from stored forecasts; outcomes are joined here and nowhere
earlier. Held-out datasets are separate case studies: their numbers are never averaged, and their source sets overlap.

In this order:
  wear    error of the estimated flank wear in um, per tool, beside two controls that know the source tools only: their mean wear, and their wear at the same
          cutting time. This is the first result.
  states  whether the later states go with more wear on the new dataset. The states keep the meaning they got on the source tools.
  life    likelihood of the first reading of at least 110 um, beside cutting time alone. The clocks differ: Nonastreda counts seconds of cutting,
          MATWI seconds of recording, about two thirds of them cutting. So this is the last result and no claim rests on it alone.
  probes  a linear readout of wear from the direct features, trained on 5, 10 or 20 readings of other tools of the new dataset: what the features know when the
          scale of wear is allowed to be learned anew. An explicit allowance of target labels, never part of the zero-shot result.

    python -B -m v3.evaluation.transfer to_matwi [more arms] [--seeds 0 1 2]"""
import json
import sys

import data.source  # noqa: F401
import numpy as np

from v3.evaluation import compare, limits
from v3.training import arms, cohorts, tasks
from v3.training.keys import code

BUDGETS, DRAWS, PENALTY = (5, 10, 20), 8, tuple(10.0 ** np.arange(-2, 5))


def readings(rec, wear):
    """(places, um) of the forecasts whose pass has a measured wear."""
    at = np.array([i for i, e in enumerate(rec["events"]) if str(e) in wear], int)
    return at, np.array([wear[str(rec["events"][i])] for i in at], float)


def by_clock(series, wear, tools):
    """Wear at a cutting time as the source tools had it: least squares on the logarithm of wear and of time, every tool counting once."""
    a, y, w = [], [], []
    for u in tools:
        rows = [(float(t), wear[str(e)]) for e, t in zip(series[u].ids, series[u].tau) if wear.get(str(e), 0) > 0 and t > 0]
        a += [[1.0, np.log(t)] for t, _ in rows]
        y += [np.log(v) for _, v in rows]
        w += [1 / len(rows)] * len(rows)
    r = np.sqrt(np.array(w))[:, None]
    (b0, b1), *_ = np.linalg.lstsq(np.array(a) * r, np.array(y) * r[:, 0], rcond=None)
    return lambda t: np.exp(b0 + b1 * np.log(np.maximum(np.asarray(t, float), 1e-9)))


def controls(role):
    """What the fit tools of a role say about wear without any signal."""
    own = [np.mean([role.labels.wear[str(e)] for e in role.source.series[u].ids if str(e) in role.labels.wear]) for u in role.fit]
    return dict(mean=float(np.mean(own)), clock=by_clock(role.source.series, role.labels.wear, role.fit))


def ranked(a, b):
    """Spearman's rank correlation, or None where one side does not change."""
    from scipy.stats import rankdata

    a, b = rankdata(np.round(a, 9)), rankdata(b)
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() and b.std() else None


def wear_of(rec, wear, known):
    at, y = readings(rec, wear)
    if not len(at):
        return None
    say, out = dict(model=np.asarray(rec["wear"], float)[at], mean=np.full(len(at), known["mean"]), clock=known["clock"](rec["tau_s"][at])), dict(n=len(at))
    for k, v in say.items():
        out[f"{k}_mae_um"], out[f"{k}_bias_um"] = float(abs(v - y).mean()), float((v - y).mean())
    out["model_rank"], out["clock_rank"] = ranked(say["model"], y), ranked(say["clock"], y)
    return out


def states_of(rec, wear):
    """Rank agreement of the expected state with wear, and the wear that goes with each state; `rises`: whether it grows from state to state among
    the states that the tool visits (at least a twentieth of its readings)."""
    at, y = readings(rec, wear)
    if not len(at):
        return None
    g = np.asarray(rec["gamma"], float)[at]
    share = g.mean(0)
    level = (g * y[:, None]).sum(0) / np.maximum(g.sum(0), 1e-12)
    seen = np.flatnonzero(share >= 0.05)
    return dict(rank=ranked(g @ np.arange(g.shape[1]), y), share=share.tolist(), wear_um=[float(level[k]) if k in seen else None for k in range(g.shape[1])],
                rises=bool((np.diff(level[seen]) > 0).all()) if len(seen) > 1 else None)


def life_of(rows, u, y):
    """Likelihood of the shared endpoint under the published law, the direct branch and cutting time alone."""
    out = {}
    for which in ("mix", "N", "P", "S", "A"):
        part = {(u, "natural"): rows[u, "natural"]}
        part = part if which == "mix" else compare.half(part, which)
        got = part and limits.tool(part[u, "natural"], y.ends[u], y)
        if got:
            out[which] = {k: got[k] for k in got if k != "width90_s"}
    return out


def ridge(x, y, new):
    """Prediction at `new` by a ridge on standardized columns; the penalty is the one with the smallest leave-one-out error on the support."""
    from sklearn.linear_model import RidgeCV

    m, s = x.mean(0), x.std(0)
    keep = s > 1e-9
    if not keep.any():
        return np.full(len(new), y.mean())
    f = lambda v: (v[:, keep] - m[keep]) / s[keep]  # noqa: E731
    return RidgeCV(alphas=[p * keep.sum() for p in PENALTY]).fit(f(x), y).predict(f(new))


def probes(rows, wear, budgets=BUDGETS, seed=0):
    """{budget: {query tool: {features: MAE in um}}}. Support: readings of other tools of the new dataset, one tool after the other, drawn anew DRAWS times."""
    data_ = {}
    for (u, view), rec in rows.items():
        if view == "natural":
            at, y = readings(rec, wear)
            if len(at):
                data_[u] = dict(y=y, direct=np.asarray(rec["x"], float)[at], observation=np.asarray(rec["z"], float)[at],
                                clock=np.log(np.maximum(np.asarray(rec["tau_s"], float)[at], 1.0))[:, None], reading=np.asarray(rec["wear"], float)[at][:, None])
    out = {}
    for n in budgets:
        for j, u in enumerate(sorted(data_)):
            others, got = [v for v in sorted(data_) if v != u], {}
            if not others:
                continue
            for draw in range(DRAWS):
                rng, picked = np.random.default_rng([seed, n, j, draw]), []
                decks = {v: list(rng.permutation(len(data_[v]["y"]))) for v in others}
                order = [others[i] for i in rng.permutation(len(others))]
                while len(picked) < n and any(decks.values()):
                    picked += [(v, decks[v].pop()) for v in order if decks[v]][: n - len(picked)]
                if len(picked) < n:
                    break
                y = np.array([data_[v]["y"][i] for v, i in picked])
                for name in ("direct", "observation", "clock", "reading"):
                    say = ridge(np.array([data_[v][name][i] for v, i in picked]), y, data_[u][name])
                    got.setdefault(name, []).append(abs(say - data_[u]["y"]).mean())
                got.setdefault("mean", []).append(abs(y.mean() - data_[u]["y"]).mean())
            if got:
                out.setdefault(str(n), {})[u] = {k: float(np.mean(v)) for k, v in got.items()}
    return out


def study(rows, y, wear, known):
    """Everything about one run. rows: {(tool, view): record}; y: `limits.Limits`."""
    out = dict(wear={}, states={}, life={})
    for u in sorted({u for u, _ in rows}):
        rec = rows[u, "natural"]
        for name, got in (("wear", wear_of(rec, wear, known)), ("states", states_of(rec, wear)), ("life", life_of(rows, u, y) if u in y.ends else None)):
            if got:
                out[name][u] = got
    return dict(out, probes=probes(rows, wear))


def tools_of(studies, *path):
    """{tool: mean over runs} of one number."""
    pool = {}
    for s in studies:
        for u, r in s[path[0]].items():
            for k in path[1:]:
                r = (r or {}).get(k)
            if r is not None:
                pool.setdefault(u, []).append(float(r))
    return {u: float(np.mean(v)) for u, v in sorted(pool.items())}


def summary(studies):
    """Tool-balanced numbers over the runs of one arm: every tool once, after the mean over rotations and seeds."""
    def told(*path):
        v = tools_of(studies, *path)
        return dict(mean=float(np.mean(list(v.values()))), worst=max(v, key=v.get), worst_value=max(v.values()), tools=len(v)) if v else None
    out = dict(wear={k: told("wear", k) for k in ("model_mae_um", "mean_mae_um", "clock_mae_um", "model_bias_um", "model_rank", "clock_rank")},
               states=dict(rank=told("states", "rank"), rises=told("states", "rises")), life={w: told("life", w, "nll") for w in ("mix", "N", "P", "S", "A")}, probes={})
    better = {c: [m - v for u, m in tools_of(studies, "wear", "model_mae_um").items() for v in [tools_of(studies, "wear", f"{c}_mae_um")[u]]] for c in ("mean", "clock")}
    out["wear"]["against"] = {c: dict(mean=float(np.mean(v)), wins=int(np.sum(np.array(v) < 0)), tools=len(v)) for c, v in better.items() if v}
    for n in BUDGETS:
        each = [s["probes"].get(str(n), {}) for s in studies]
        names = sorted({k for e in each for r in e.values() for k in r})
        if names:
            out["probes"][str(n)] = {k: float(np.mean([np.mean([e[u][k] for e in each if u in e]) for u in sorted({u for e in each for u in e})])) for k in names}
    return out


def run(arm, seeds=(0,), root=None):
    """Joins the outcomes of the held-out dataset to the finished runs of one arm and keeps the result."""
    holdout, version = cohorts.of(arm)
    if holdout not in cohorts.HOLDOUTS:
        raise ValueError(f"{arm} holds no dataset out")
    rotations, root = cohorts.ROTATIONS[holdout]["inner"], tasks.home() if root is None else root
    stored = {s: compare.load(arm, [0], rotations, s, root)[0] for s in seeds}                  # all forecasts are there before any outcome is read
    options = json.dumps(arms.configure(arm)[2], sort_keys=True)
    known = [controls(tasks.material(0, f"inner{k}", rotations, 0, options)[0]) for k in range(rotations)]
    y, wear, _, _ = compare.truth(f"transfer of {arm}, seeds {list(seeds)}: wear, states, shared endpoint and probes with {BUDGETS} readings", cohort=(holdout, version))
    studies = [study(rows, y, wear, known[k]) for s in seeds for k, rows in enumerate(stored[s])]
    out = dict(arm=arm, held_out=holdout, endpoint=version, seeds=list(seeds), code=code(), summary=summary(studies), runs=studies)
    path = root / "scores" / f"transfer-{arm}-s{'_'.join(map(str, seeds))}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf8")
    return out


def lines(out):
    s, f = out["summary"], lambda v, d=1: "-" if v is None else f"{v['mean']:.{d}f}"
    w = s["wear"]
    yield f"{out['arm']} -> {out['held_out']}, seeds {out['seeds']}"
    if w["model_mae_um"]:
        yield f"  wear, um: model {f(w['model_mae_um'])}, source mean {f(w['mean_mae_um'])}, cutting time {f(w['clock_mae_um'])}; bias {f(w['model_bias_um'])}; worst {w['model_mae_um']['worst']} {w['model_mae_um']['worst_value']:.1f}"
        yield "  better than " + ", ".join(f"{k} on {v['wins']} of {v['tools']} tools" for k, v in w["against"].items())
    yield f"  states: rank agreement with wear {f(s['states']['rank'], 2)}, wear rises with the state on a share of {f(s['states']['rises'], 2)} of the tools"
    yield "  shared endpoint, NLL: " + ", ".join(f"{k} {f(v, 2)}" for k, v in s["life"].items() if v)
    for n, r in s["probes"].items():
        yield f"  probe with {n} readings, um: " + ", ".join(f"{k} {v:.1f}" for k, v in r.items())


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(prog="v3.evaluation.transfer")
    p.add_argument("arms", nargs="+")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    a = p.parse_args(argv)
    for arm in a.arms:
        print("\n".join(lines(run(arm, tuple(a.seeds)))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
