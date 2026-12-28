"""P10 to P12 on collected forecasts (V3 handbook 10, 12, 14): corrections from out-of-fold forecasts, costs of photo policies, and the locked
look at the outer test tools.

The order cannot be turned round. P10 fits every correction and the filter gain on the validation tools of a fold and writes them down. `lock`
then records which arms, seeds, corrections and questions go outside, with the hashes of all of it. P12 refuses to join an outer outcome
without that file, or when anything named in it has changed since."""
import hashlib
import json
import time
from pathlib import Path

import data.source  # noqa: F401
import numpy as np
import torch

from evaluation import stability
from v3.evaluation import compare, limits, records
from v3.training import arms, cohorts, keys, tasks
from v3.uncertainty import calibrate
from v21.evaluation import inspection, policies, scores
from v21.evaluation import records as files

LOCK = compare.ROOT / "experiments/locked.json"
VIEW = "natural"


def natural(rows):
    return {u: r for role in rows for (u, v), r in role.items() if v == VIEW}


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=float), encoding="utf8", newline="\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---- P10 ---------------------------------------------------------------------------------------------------------------------------------
def gain(pool):
    """The gain of the registered M3 filter for a locked forecast, chosen on all validation tools of its fold."""
    p = [dict(predictions={u: {"physical/natural": dict(events=list(map(str, r["events"])), tau_s=np.asarray(r["tau_s"], float).tolist(), mean=scores.points(r)["mean"].tolist(),
                                                        y=[y.get(e) for e in r["events"]])}}) for u, (r, y) in pool.items()]
    return float(stability.filter_existing_m3(p)["gain"])


def uncertainty(arm, y, folds=range(10), rotations=9, seeds=(0, 1, 2), root=None, code=None):
    """Scores of the raw and of every corrected forecast, of the average over seeds and of the average over seeds and adapter draws, all on tools
    that no correction saw; and the numbers a locked forecast of each fold will be corrected with."""
    root = tasks.home() if root is None else Path(root)
    rows, fixed, limits, spread = {}, {}, {}, {}

    def add(name, u, fold, seed, s):
        rows.setdefault(name, {}).setdefault(u, []).append(dict(s, fold=fold, seed=seed))
    for f in folds:
        members = {}
        for s in seeds:
            got = natural(compare.load(arm, [f], rotations, s, root, code)[f])
            pool = {u: (r, y) for u, r in got.items()}
            laws, t = calibrate.corrected(pool)
            for name, each in laws.items():
                for u, (law, _, _) in each.items():
                    add(name, u, f, s, calibrate.score(law, t[u]))
            limits[f"{f}/{s}"] = {u: {k: v for k, v in i.items() if k != "interval"} for u, i in calibrate.intervals(pool).items()}
            fixed[f"{f}/{s}"] = dict(calibrate.frozen(pool), gain=gain(pool))
            for u, r in got.items():
                members.setdefault(u, []).append((s, r))
        whole = {u: calibrate.ensemble([r for _, r in v]) for u, v in members.items() if len(v) == len(seeds)}
        if len(seeds) > 1:
            pool = {u: (r, y) for u, r in whole.items()}
            laws, t = calibrate.corrected(pool)
            for name, each in laws.items():
                for u, (law, _, _) in each.items():
                    add(f"ensemble, {name}", u, f, "all", calibrate.score(law, t[u]))
            fixed[f"{f}/all"] = dict(calibrate.frozen(pool), gain=gain(pool))
        draws = sampled(arm, f, rotations, seeds, root, code)
        for u, by_seed in draws.items():
            r = calibrate.ensemble([d for each in by_seed for d in each])
            keep, t = calibrate.audited.known(r, y)
            if keep.any():
                add("ensemble with adapter draws", u, f, "all", calibrate.score(records.law(r)[torch.from_numpy(keep).nonzero()[:, 0]], t))
            if "parts_mean" in by_seed[0][0]:
                parts, _ = calibrate.sources(by_seed)
                total = sum(v.mean() for v in parts.values())
                spread.setdefault(u, []).append({k: float(v.mean() / total) for k, v in parts.items()})
    mean = {name: {u: {k: float(np.mean([r[k] for r in v])) for k in v[0] if k not in ("fold", "seed")} for u, v in each.items()} for name, each in rows.items()}
    return dict(arm=arm, scores=mean, frozen=fixed, conformal=limits, spread={u: {k: float(np.mean([r[k] for r in v])) for k in v[0]} for u, v in spread.items()})


def sampled(arm, fold, rotations, seeds, root, code):
    """{tool: [[record of every adapter draw] of every seed]} where the study of P10 has run for all seeds."""
    out = {}
    for s in seeds:
        for k in range(rotations):
            path = tasks.folder(tasks.run_of(arm, s, fold, f"inner{k}", rotations), root, code) / "draws.npz"
            if not path.exists():
                return {}
            got = files.read(path)[1]
            for u in {u for u, _ in got}:
                out.setdefault(u, {}).setdefault(s, []).extend(r for (w, _), r in sorted(got.items()) if w == u)
    return {u: [v[s] for s in seeds] for u, v in out.items() if set(v) == set(seeds)}


# ---- P11 ---------------------------------------------------------------------------------------------------------------------------------
def costs(arm, y, ends, folds=range(10), rotations=4, seeds=(0,), root=None, code=None, unused=(0.0, 1.0)):
    """Cost of every photo policy per tool, from the times it chose. ends {tool: life in seconds}; a tool counts once however often it was replayed.
    Regret and reversals come from the simulation alone and need no outcome."""
    rows, quality = {}, []
    for s in seeds:
        for f in folds:
            for k in range(rotations):
                place = tasks.folder(tasks.run_of(arm, s, f, f"inner{k}", rotations), root, code)
                if not (place / "study.json").exists():
                    continue
                got = json.loads((place / "study.json").read_text(encoding="utf8"))
                done = json.loads((place / "done.json").read_text(encoding="utf8"))
                mean_life = float(np.mean([ends[u] for u in (*done["fit"], *done["held"]) if u in ends]))
                for u, one in got["tools"].items():
                    quality += [dict(tool=u, fold=f, seed=s, **{n: j[n] for n in ("ratio", "price", "reversals", "difference", "noise")}, regret={n: float(np.mean(v)) for n, v in j["regret"].items()})
                                for j in one["judged"]]
                    times = {int(op): t for op, t in one["times"].items()}
                    for p in one["simulated"]:
                        for w in unused:
                            r = inspection.scored(p, times, ends[u], p["ratio"], p["price"], mean_life, w)
                            rows.setdefault((p["policy"], p["ratio"], p["price"], p["late"], w), {}).setdefault(u, []).append(r)
    out = []
    for (policy, ratio, price, late, w), each in sorted(rows.items(), key=str):
        one = {u: {k: float(np.mean([float(r[k]) for r in v if r[k] is not None])) for k in ("cost", "photos", "used", "missed") if any(r[k] is not None for r in v)} for u, v in each.items()}
        top = sorted((r["cost"] for r in one.values() if "cost" in r), reverse=True)
        out.append(dict(policy=policy, ratio=ratio, price=price, late=late, unused=w, tools=len(one), cost=float(np.mean(top)), worst_cost=top[0], tail_cost=float(np.mean(top[: max(1, len(top) // 5)])),
                        photos=float(np.mean([r["photos"] for r in one.values()])), missed=float(np.sum([r.get("missed", 0) for r in one.values()])),
                        per_tool={u: r.get("cost") for u, r in one.items()}))
    return dict(arm=arm, policies=out, quality=quality)


# ---- the lock ----------------------------------------------------------------------------------------------------------------------------------
def lock_of(names):
    """One lock per dataset and endpoint."""
    cohort = cohorts.shared(names)
    return LOCK if cohort == (cohorts.MAIN, "released") else LOCK.with_name(f"locked-{'-'.join(cohort)}.json")


def seconds(known):
    """Corrections and policies are fitted on endpoints known to the second."""
    if isinstance(known[0], limits.Limits):
        raise SystemExit("this endpoint is known only as an interval: its forecasts are compared by likelihood (score), and P10 to P12 do not apply")
    return known


def lock(finalists, reason, root=None, path=None, seeds=(0, 1, 2), rotations=None, folds=None):
    """Writes down what goes outside. reason: why these arms, from inner results only. Refuses to replace a lock."""
    dataset = cohorts.shared(finalists)[0]
    path, root = Path(path or lock_of(finalists)), tasks.home() if root is None else Path(root)
    rotations, folds = rotations or cohorts.ROTATIONS[dataset]["locked"], cohorts.FOLDS[dataset] if folds is None else folds
    if path.exists():
        raise FileExistsError(f"{path}: the choice is made; a new one is a new experiment with a file of its own")
    code = keys.code()
    fixes = {a: hashlib.sha256((root / "locked" / code[:12] / f"{a}-uncertainty.json").read_bytes()).hexdigest() for a in finalists}
    data = dict(arms={a: arms.config_sha(a) for a in finalists}, code=code, commit=compare.commit(), seeds=list(seeds), rotations=rotations, folds=list(folds), corrections=fixes, reason=reason,
                primary=compare.PRIMARY, guards=compare.GUARDS, main=dict(model="average over seeds, raw", beside=["filtered", "map"], references=["P", "A"]), written=time.strftime("%Y-%m-%d %H:%M:%S"))
    write(path, data)
    return data


def opened(path=None, root=None):
    """The lock, after checking that everything it names is still what it was."""
    path, root = Path(path or LOCK), tasks.home() if root is None else Path(root)
    if not path.exists():
        raise SystemExit(f"no outer test tool is scored before experiments/{path.name} exists: run P10, choose from inner results, then `lock`")
    data = json.loads(path.read_text(encoding="utf8"))
    if data["code"] != keys.code():
        raise SystemExit(f"the lock belongs to code {data['code'][:12]}, this is {keys.code()[:12]}")
    for a, sha in data["arms"].items():
        if arms.config_sha(a) != sha:
            raise SystemExit(f"{a} has changed since the lock")
        if hashlib.sha256((root / "locked" / data["code"][:12] / f"{a}-uncertainty.json").read_bytes()).hexdigest() != data["corrections"][a]:
            raise SystemExit(f"the corrections of {a} have changed since the lock")
    return data


def outside(data, y, wear, classes, ends, root=None):
    """Scores of the locked arms on the outer test tools: the average over seeds is the forecast that counts, every seed is shown beside it."""
    root, out = tasks.home() if root is None else Path(root), {}
    for arm in data["arms"]:
        fixed = json.loads((root / "locked" / data["code"][:12] / f"{arm}-uncertainty.json").read_text(encoding="utf8"))["frozen"]
        each = {s: compare.load(arm, data["folds"], data["rotations"], s, root, data["code"], role="refit") for s in data["seeds"]}
        whole, more = {}, {}
        for f in data["folds"]:
            keys_ = each[data["seeds"][0]][f][0].keys()
            whole[f] = [{k: calibrate.ensemble([each[s][f][0][k] for s in data["seeds"]]) for k in keys_}]
            c = fixed[f"{f}/all"] if f"{f}/all" in fixed else fixed[f"{f}/{data['seeds'][0]}"]
            for (u, v), r in whole[f][0].items():
                if v != VIEW:
                    continue
                keep, t = calibrate.audited.known(r, y)
                if keep.any():
                    law = records.law(r)[torch.from_numpy(keep).nonzero()[:, 0]]
                    more[u] = dict(raw=calibrate.score(law, t), map=calibrate.score(calibrate.Calibrated(law, c["map"]), t),
                                   filtered=scores.tool(r, y, stability.countdown(scores.points(r)["mean"], r["tau_s"], c["gain"])), gain=c["gain"])
        single = {str(s): compare.measured(g, y, wear, classes, ends) for s, g in each.items()}
        out[arm] = dict(mix=compare.measured(whole, y, wear, classes, ends)["mix"], seeds={s: m["mix"] for s, m in single.items()}, corrected=more,
                        **{h: compare.mean_of([m[h] for m in single.values()]) for h in compare.HALVES if all(h in m for m in single.values())})
        out[arm]["claims"] = {h: compare.claims(out[arm]["mix"], out[arm][h]) for h in ("P", "A") if h in out[arm]}
    return out


# ---- the stages ------------------------------------------------------------------------------------------------------------------------------------
def run(args, stages):
    root, code = tasks.home(), keys.code()
    names = args.arms or ["full"]
    names = [n + arms.LIGHT if args.light and not n.endswith(arms.LIGHT) else n for n in map(arms.named, names)]
    cohort = cohorts.shared(names)
    place, rotations = root / "locked" / code[:12], cohorts.ROTATIONS[cohort[0]][args.protocol]
    args.folds = args.folds or list(cohorts.FOLDS[cohort[0]])
    if "P11a" in stages or "P11b" in stages:
        from v3 import device
        from v3.decisions import study
        device.use(args.device)
        for n in names:
            for s in args.seeds:
                for f in args.folds:
                    for k in range(rotations):
                        study.run(tasks.run_of(n, s, f, f"inner{k}", rotations), root)
    if "P10" in stages:
        y = seconds(compare.truth(f"P10: corrections of {' '.join(names)} from inner validation tools", args.folds, cohort))[0]
        for n in names:
            print(n, write(place / f"{n}-uncertainty.json", uncertainty(n, y, args.folds, rotations, tuple(args.seeds), root))[:12])
    if "P11b" in stages:
        y, _, _, ends = seconds(compare.truth(f"P11b: costs of the photo policies of {' '.join(names)} on inner validation tools", args.folds, cohort))
        for n in names:
            print(n, write(place / f"{n}-policies.json", costs(n, y, ends, args.folds, rotations, tuple(args.seeds), root))[:12])
    if "P12" in stages:
        data = opened(lock_of(names), root)
        known = seconds(compare.truth(f"P12: the locked look at the outer test tools, {' '.join(data['arms'])}", data["folds"], cohort))
        print("P12", write(place / f"outside{lock_of(names).stem.removeprefix('locked')}.json", outside(data, *known, root=root))[:12])
    return 0


__all__ = ["costs", "gain", "lock", "opened", "outside", "policies", "run", "uncertainty"]
