"""Result tables. Inner results at any time; outer scores only for a comparison that was frozen and committed first.

  python -B -m evaluation.report screen --arms wp09_A1 m1_zero m1_physical     inner out-of-fold comparison
  python -B -m evaluation.report pairs --arms m4_repaired:m4_zero --name wave3-pairs    any two arms, for example a zero-input control
  python -B -m evaluation.report freeze --arms ... --rotations 9 --seeds 0 1 2  lists arms, hashes and rules; commit it
  python -B -m evaluation.report final                                          joins the labels of the test tools, once

Per tool first (mean over the folds and seeds that forecast it), then the plain mean over tools.
"""
import argparse
import json
import math
import subprocess
from datetime import date
from functools import lru_cache

import data.source  # noqa: F401
import numpy as np

from data import cohort as cohorts
from data import features
from data.release import ROOT
from evaluation import calibration, controls, metrics, robustness, stability
from models.prognostics import Lifetime
from training import refit
from training.arms import load

NATURAL = robustness.NATURAL
FROZEN = ROOT / "docs/release/frozen.json"


def average(rows):
    """Mean of every number present in at least one row."""
    keys = {k for r in rows for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return {k: float(np.mean([r[k] for r in rows if r.get(k) is not None])) for k in keys}


def truth_of(p):
    return {e: y for e, y in zip(p["events"], p["y"]) if y is not None and y > 0}


def read_inner(arm, seeds, rotations, folds):
    """{(seed, fold): inner results}. Missing roles stop the report instead of changing the comparison."""
    out = {}
    for s in seeds:
        config = refit.config_sha256(load()[arm], s, rotations)
        for k in folds:
            out[s, k] = refit.inner_results(arm, k, s, rotations, config)
    return out


def held_out_gains(results):
    """Filter gain for each validation tool, fitted on the other validation tools of the same fold."""
    return {u: stability.filter_existing_m3([r for r in results if u not in r["predictions"]])["gain"]
            for r in results for u in r["predictions"]} if len(results) > 1 else {}


def collect(inner):
    """{tool: scores} raw and filtered, {view: {tool: mae...}}, wear, classes and stability of one arm."""
    raw, smooth, views, wear, classes, moves = {}, {}, {}, {}, {}, {}
    for results in inner.values():
        gains = held_out_gains(results)
        for r in results:
            for u, by_view in r["predictions"].items():
                for name, p in by_view.items():
                    views.setdefault(name, {}).setdefault(u, []).append(metrics.forecast(p, truth_of(p)))
                p = by_view[NATURAL]
                y = truth_of(p)
                raw.setdefault(u, []).append(metrics.forecast(p, y))
                if u in gains:
                    q = stability.filtered(p, gains[u])
                    smooth.setdefault(u, []).append(metrics.forecast(q, y))
                    moves.setdefault(u, []).append({**{f"raw_{k}": v for k, v in (stability.jitter(p) or {}).items()},
                                                    **{f"filtered_{k}": v for k, v in (stability.jitter(q) or {}).items()}})
                if "wear" in p:
                    wear.setdefault(u, []).append(metrics.wear(p, r["wear_truth"]))
                if "used" in p:
                    classes.setdefault(u, []).append(metrics.classes(p, r["class_truth"]))
    mean = lambda d: {u: average([x for x in v if x]) for u, v in d.items()}  # noqa: E731
    return dict(raw=mean(raw), filter_existing_m3=mean(smooth), views={n: mean(v) for n, v in views.items()}, wear=mean(wear),
                classes=mean(classes), jitter=mean(moves))


@lru_cache
def control_scores(rotations, folds):
    """{control: {tool: scores}}, each fitted on the fit tools of the same role as the arms. `filtered_mae_s` is the error
    after the arms' own filter, whose gain is fitted in the same way: on the other validation tools of the fold."""
    s, out = refit.settings(), {}
    for k in folds:
        c = features.cohort(k, text="none", rotations=rotations)
        lab, records = cohorts.labels(s["dataset"], s["cohort"], sorted(c.fold["train"]), c.events), {}
        for role in refit.inner_roles(rotations):
            r = refit.roles(s["dataset"], c.fold, k, role)
            for name, by_tool in controls.life(c.series, lab, r["fit"], r["predict"]).items():
                for u, values in by_tool.items():
                    tau = dict(zip(map(str, c.series[u].ids), c.series[u].tau))
                    out.setdefault(name, {}).setdefault(u, []).append(controls.score(values, lab.eligible, tau))
                    p = dict(events=list(values), tau_s=[tau[e] for e in values], mean=list(map(float, values.values())),
                             y=[lab.eligible.get(e) for e in values])
                    records.setdefault(name, []).append(dict(predictions={u: {NATURAL: p}}))
        for name, rows in records.items():
            gains, seen = held_out_gains(rows), {}
            for r in rows:
                for u, v in r["predictions"].items():
                    if u in gains:
                        p, i = v[NATURAL], seen.get(u, 0)
                        q = stability.filtered(p, gains[u])
                        error = controls.score(dict(zip(q["events"], q["mean"])), lab.eligible, dict(zip(p["events"], p["tau_s"])))
                        mine = out[name][u][len(out[name][u]) - sum(u in x["predictions"] for x in rows) + i]
                        mine["filtered_mae_s"], seen[u] = error["mae_s"], i + 1
    return {n: {u: average(v) for u, v in d.items()} for n, d in out.items()}


def blend(inner):
    """Weight of the neural forecast against the age-only one, per fold, from inner forecasts only."""
    rows = []
    for (_, k), results in inner.items():
        train = {u for r in results for u in (*r["fit_scope"], *r["monitor_scope"], *r["query_scope"])}
        pool = calibration.Pool(train, results)
        rows.append(calibration.blend_weight(pool, {r["role"]: Lifetime(**r["lifetime"]) for r in results}))
    keys = ("g", "nll_neural", "nll_age_only", "held_out")
    return {k: float(np.mean([r[k] for r in rows if r[k] is not None])) for k in keys}


def seed_noise(rotations, folds):
    """Relative change of equal-tool MAE between runs of the same arm that differ only in their seed. None until all exist."""
    s = refit.settings()
    arm, seeds = s["noise"]["arm"], [*s["seeds"], *s["noise"]["seeds"]]
    try:
        by_seed = {i: collect(read_inner(arm, (i,), rotations, folds))["raw"] for i in seeds}
    except FileNotFoundError:
        return None
    pairs = {f"{b} against {a}": metrics.paired(by_seed[b], by_seed[a]) for i, a in enumerate(seeds) for b in seeds[i + 1:]}
    return dict(arm=arm, mean_mae_s={i: metrics.summary(v)["mean"] for i, v in by_seed.items()},
                relative={k: v["relative"] for k, v in pairs.items()}, largest=max(abs(v["relative"]) for v in pairs.values()),
                largest_on_one_tool_s=max(abs(d) for v in pairs.values() for d in v["per_tool"].values()))


def screen(names, seeds=(0,), rotations=4, folds=tuple(range(10))):
    arms, out = load(), dict(kind="inner out-of-fold, exploratory", rotations=rotations, seeds=list(seeds), folds=list(folds), arms={})
    ctrl = control_scores(rotations, tuple(folds))
    out["controls"] = {n: metrics.summary(v) for n, v in ctrl.items()}
    for n, v in ctrl.items():
        smooth = [x["filtered_mae_s"] for x in v.values() if "filtered_mae_s" in x]
        out["controls"][n]["filter_existing_m3"] = float(np.mean(smooth)) if len(smooth) == len(v) else None
    out["seed_noise"] = noise = seed_noise(rotations, tuple(folds))
    done, inner = {}, {}
    for n in names:
        inner[n] = read_inner(n, seeds, rotations, folds)
        done[n] = collect(inner[n])
    for n in names:
        c, parent = done[n], arms[n].parent
        fits = [r for v in inner[n].values() for r in v]
        row = dict(parent=parent, change=arms[n].change, config_sha256={r["config_sha256"] for r in fits}.pop(),
                   commits=sorted({r["commit"] for r in fits}), fits=len(fits), parameters=fits[0]["diagnostics"]["parameters"]["all"],
                   median_fit_s=float(np.median([r["wall_s"] for r in fits])), warnings=sum(len(r["warnings"]) for r in fits),
                   raw=metrics.summary(c["raw"]), filter_existing_m3=metrics.summary(c["filter_existing_m3"]),
                   scores=average(list(c["raw"].values())), per_tool={u: v["mae_s"] for u, v in sorted(c["raw"].items())},
                   jitter=average(list(c["jitter"].values())), outages=robustness.table(c["views"]),
                   degradation_s=robustness.degradation(c["views"])["mean_s"], blend=blend(inner[n]),
                   interactions=float(np.mean([v["eligible"] if v["eligible"] is not None else v["interactions"]
                                               for r in fits for v in r["diagnostics"]["tools"].values()])))
        if c["wear"]:
            row["wear"] = average(list(c["wear"].values()))
        if c["classes"]:
            row["classes"] = average([v for v in c["classes"].values() if v])
        against = {k: v for k, v in ctrl.items() if k in ("constant", "elapsed_life")}
        if parent in done:
            against[parent] = done[parent]["raw"]
            row["accuracy_screen"] = metrics.gate(c["raw"], done[parent]["raw"], limits=refit.settings()["screens"])
            # information beside the registered gate, never instead of it
            row["gain_above_seed_noise"] = None if noise is None else row["accuracy_screen"]["relative_mae"] < -noise["largest"]
            row["robustness_screen"] = robustness.gate(c["views"], done[parent]["views"], limits=refit.settings()["screens"])
        row["difference_s"] = {k: {x: v for x, v in metrics.paired(c["raw"], ref).items() if x != "per_tool"} for k, ref in against.items()}
        out["arms"][n] = row
    return out


def pairs(names, seeds=(0,), rotations=4, folds=tuple(range(10))):
    """Any two arms, tool by tool, raw and after the same filter. Beside them: how far the common parent moves between seeds."""
    s = refit.settings()["noise"]["arm"], [*refit.settings()["seeds"], *refit.settings()["noise"]["seeds"]]
    couples = [tuple(n.split(":")) for n in names]
    done = {n: collect(read_inner(n, seeds, rotations, folds)) for n in sorted({n for c in couples for n in c})}
    noise = {i: collect(read_inner(s[0], (i,), rotations, folds)) for i in s[1]}

    def both(a, b):
        return {k: metrics.paired(a[k], b[k]) for k in ("raw", "filter_existing_m3")}
    seed = [both(noise[b], noise[a]) for i, a in enumerate(s[1]) for b in s[1][i + 1:]]
    return dict(kind="inner out-of-fold, exploratory", rotations=rotations, seeds=list(seeds), folds=list(folds),
                seed_noise={k: max(abs(v[k]["relative"]) for v in seed) for k in ("raw", "filter_existing_m3")},
                pairs={f"{a}:{b}": both(done[a], done[b]) for a, b in couples})


def pairs_text(result):
    def cell(d):
        return f"{d['mean_s']:+.0f} s ({d['relative']:+.1%}) [{d['ci95_s'][0]:.0f}, {d['ci95_s'][1]:.0f}], {d['improved']}/{d['tools']}"
    n = result["seed_noise"]
    return "\n".join(["| First arm minus second | Raw | Same filter |", "|---|---|---|",
                      *(f"| `{k.replace(':', '` - `')}` | {cell(v['raw'])} | {cell(v['filter_existing_m3'])} |" for k, v in result["pairs"].items()),
                      f"\nLargest change of the common parent between seeds: {n['raw']:.1%} raw, {n['filter_existing_m3']:.1%} filtered."])


def text(result):
    """The main table in Markdown."""
    rows = ["| Arm | MAE s | Filtered s | Worst tool | Bias slope | Coverage 90% (width s) | NLL | Outage rise s | vs parent | vs elapsed |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for n, v in result["controls"].items():
        smooth = "" if v["filter_existing_m3"] is None else f"{v['filter_existing_m3']:.0f}"
        rows.append(f"| {n} | {v['mean']:.0f} | {smooth} | {v['worst']} {v['worst_value']:.0f} | {v.get('bias_against_life_slope', math.nan):.2f} | | | | | |")
    for n, r in result["arms"].items():
        d, s = r["difference_s"], r["scores"]

        def change(k):
            return "" if k not in d else f"{d[k]['mean_s']:+.0f} [{d[k]['ci95_s'][0]:.0f}, {d[k]['ci95_s'][1]:.0f}], {d[k]['improved']}/{d[k]['tools']}"
        rows.append(f"| {n} | {r['raw']['mean']:.0f} | {r['filter_existing_m3']['mean']:.0f} | {r['raw']['worst']} {r['raw']['worst_value']:.0f} "
                    f"| {r['raw'].get('bias_against_life_slope', math.nan):.2f} | {s['coverage90']:.2f} ({s['width_s']:.0f}) | {s['nll']:.2f} "
                    f"| {r['degradation_s']:.0f} | {change(r['parent'])} | {change('elapsed_life')} |")
    n = result["seed_noise"]
    rows.append("\nSeed noise: not measured yet; a one-seed difference cannot be told from a random start." if n is None else
                f"\nSeed noise: {n['arm']} alone moves by up to {n['largest']:.1%} between seeds "
                f"({n['largest_on_one_tool_s']:.0f} s on one tool). Smaller gains are not distinguishable from a random start.")
    return "\n".join(rows)


# ---- final comparison --------------------------------------------------------------------------------------------
def postprocess(results):
    """Everything fitted after training, from the inner forecasts of one fold."""
    train = {u for r in results for u in (*r["fit_scope"], *r["monitor_scope"], *r["query_scope"])}
    pool = calibration.Pool(train, results)
    bases = {r["role"]: Lifetime(**r["lifetime"]) for r in results}
    return dict(gain=stability.filter_existing_m3(results)["gain"], countdown=stability.countdown_benchmark(results)["gain"],
                interval=calibration.interval_scale(pool), warning=calibration.warning_threshold(pool),
                blend=calibration.blend_weight(pool, bases))


def freeze(names, seeds, rotations, folds=tuple(range(10))):
    """Fixes arms, configurations, post-processing and forecast hashes before any test label is read."""
    if FROZEN.exists():
        raise FileExistsError(f"{FROZEN} exists: a frozen comparison is never replaced")
    fits = {}
    for n in names:
        for s in seeds:
            config = refit.config_sha256(load()[n], s, rotations)
            for k in folds:
                r = json.loads(refit.location(n, k, s, "refit", rotations).read_bytes())
                if r["config_sha256"] not in refit.accepted(config) or refit.sha(r["predictions"]) != r["predictions_sha256"]:
                    raise RuntimeError(f"{r['run_id']}: configuration or forecasts changed")
                fits[r["run_id"]] = dict(arm=n, seed=s, fold=k, predictions_sha256=r["predictions_sha256"], config_sha256=config,
                                         postprocess=postprocess(refit.inner_results(n, k, s, rotations, config)))
    out = dict(arms=list(names), seeds=list(seeds), rotations=rotations, folds=list(folds), primary=refit.settings()["primary"],
               screens=refit.settings()["screens"], bootstrap=refit.settings()["bootstrap"], fits=fits)
    refit.write(FROZEN, out)
    return out


def committed(path):
    return subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--", str(path)]).returncode == 0 and \
        subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", str(path)], capture_output=True).returncode == 0


def final():
    """Joins the test tools' labels to the frozen forecasts. The look is written to docs/EXPOSURE.md before it happens."""
    if not FROZEN.exists() or not committed(FROZEN):
        raise PermissionError("freeze the comparison and commit docs/release/frozen.json first")
    f, s = json.loads(FROZEN.read_bytes()), refit.settings()
    with (ROOT / "docs/EXPOSURE.md").open("a", encoding="utf8", newline="\n") as log:
        log.write(f"| {date.today()} | Outer scores of the frozen comparison: {', '.join(f['arms'])} | Nonastreda, folds {f['folds']} | "
                  "Final report; no arm may be changed because of it |\n")
    rows = {}
    for run_id, x in f["fits"].items():
        r = json.loads(refit.location(x["arm"], x["fold"], x["seed"], "refit", f["rotations"]).read_bytes())
        if refit.sha(r["predictions"]) != x["predictions_sha256"]:
            raise RuntimeError(f"{run_id}: forecasts changed after the freeze")
        c = features.cohort(x["fold"], text="none", rotations=f["rotations"])
        lab = cohorts.labels(s["dataset"], s["cohort"], r["query_scope"], c.events)
        post = x["postprocess"]
        base = Lifetime(**r["lifetime"])
        for u, by_view in r["predictions"].items():
            scored = {n: metrics.forecast(p, lab.eligible, post["interval"]["scale"] or 1.0) for n, p in by_view.items()}
            p, y = metrics.pick(by_view[NATURAL], lab.eligible)
            mixed = metrics.mixture(p, base, post["blend"]["g"])
            blended = dict(nll=float(-mixed.log_density(y).mean()), mae_s=float(np.mean(abs(mixed.quantile(0.5) - y))))
            rows.setdefault(x["arm"], {}).setdefault(u, []).append(dict(
                raw=scored[NATURAL], views=scored, blend=blended,
                filter_existing_m3=metrics.forecast(stability.filtered(by_view[NATURAL], post["gain"]), lab.eligible)))
    out = dict(kind="outer, sealed forecasts", fits=len(f["fits"]), arms={}, **{k: f[k] for k in ("rotations", "seeds", "folds")})
    kinds = ("raw", "filter_existing_m3", "blend")
    scores = {a: {k: {u: average([r[k] for r in v]) for u, v in d.items()} for k in kinds} for a, d in rows.items()}
    parents = load()
    for a, d in scores.items():
        views = {n: {u: average([r["views"][n] for r in v]) for u, v in rows[a].items()} for n in next(iter(rows[a].values()))[0]["views"]}
        out["arms"][a] = dict(raw=metrics.summary(d["raw"]), filter_existing_m3=metrics.summary(d["filter_existing_m3"]),
                              blend=average(list(d["blend"].values())), scores=average(list(d["raw"].values())),
                              per_tool=d["raw"], outages=robustness.table(views))
        if parents[a].parent in scores:
            out["arms"][a]["against_parent"] = metrics.paired(d["raw"], scores[parents[a].parent]["raw"])
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("action", choices=("screen", "pairs", "freeze", "final"))
    a.add_argument("--arms", nargs="+", default=[])
    a.add_argument("--rotations", type=int, default=4)
    a.add_argument("--seeds", type=int, nargs="+", default=[0])
    a.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    a.add_argument("--name", default="screen")
    x = a.parse_args()
    if x.action in ("screen", "pairs"):
        make, show = (screen, text) if x.action == "screen" else (pairs, pairs_text)
        out = make(x.arms, x.seeds, x.rotations, tuple(x.folds))
        refit.write(ROOT / f"docs/results/{x.name}.json", out)
        (ROOT / f"docs/results/{x.name}.md").write_text(show(out) + "\n", encoding="utf8", newline="\n")
        print(show(out))
    elif x.action == "freeze":
        print(len(freeze(x.arms, x.seeds, x.rotations, tuple(x.folds))["fits"]), "refits frozen; commit docs/release/frozen.json")
    else:
        refit.write(ROOT / "docs/results/final.json", final())


if __name__ == "__main__":
    main()
