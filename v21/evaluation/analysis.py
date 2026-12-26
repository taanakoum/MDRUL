"""The registered comparison of arms (V21-F1, M, K1): one table of measures per arm and tool, then paired contrasts.

  python -m v21.evaluation.analysis full f0000 --folds 0 1 2

Every role validates one tool. A tool's numbers are averaged over the roles that validated it, then tools count equally."""
import argparse
import hashlib
import json

import data.source  # noqa: F401
import numpy as np

from v21.evaluation import diagnosis, factorial, records, revisions, scores
from v21.training import runs, store

WITHOUT = ("no_force_8x5", "no_force_feed_8x5", "no_photo_16x5", "no_both_24x3")  # outages among the monitor views
ALTERED = records.NAMES[1:]
# measure of each factor (V21-F1); lower is better
PRIMARY = dict(A=("mae_s", "crps_s"), B=("wear_next_um", "early_nll"), C=("outage_nll", "quiet_p90_s"), D=("near_over_s", "brier300"))
SCREEN = dict(accuracy=0.03, robustness=0.05, small_rise_s=15.0, gain_s=10.0, worse=0.02, late=0.05)


def outage(view):
    return view in WITHOUT or "/subset/" in view


def natural(r, y, wear, classes):
    """Numbers of one tool in one role, undamaged replay."""
    s = scores.tool(r, y)
    if s is None:
        return None
    keep = np.array([y.get(e) is not None and y[e] > 0 for e in r["events"]])
    early = dict.fromkeys(r["events"][keep][: max(1, int(np.ceil(keep.sum() / 3)))])
    s["early_nll"] = scores.tool(r, {e: y[e] for e in early})["nll"]
    if "new" in r:
        s.update({k: v for k, v in revisions.stability(r).items() if k.startswith(("quiet_p", "news_p", "second"))})
    for name, got in (("wear_next_um", diagnosis.ahead(r, wear)), ("wear_now_um", diagnosis.wear(r, wear, "wear" if "wear" in r else "state_wear"))):
        if got:
            s[name] = got["mae_um"]
    c = diagnosis.classes(r, classes) if "used" in r and classes else None
    if c:
        s.update(class_accuracy=c["balanced_accuracy"], class_brier=c["brier"])
    return s


def measures(folds, y, wear, classes=None):
    """{tool: {measure: number}} of one arm. folds: {fold: [stored rows of its roles]}."""
    pool = {}

    def add(u, row):
        for k, v in row.items():
            if v is not None:
                pool.setdefault(u, {}).setdefault(k, []).append(v)
    for rows in folds.values():
        rows = [scores.prepared(r) for r in rows]
        gains = scores.held_out_gains(rows, y)
        for k, r in enumerate(rows):
            for u in {u for u, _ in r}:
                own = natural(r[u, "natural"], y, wear, classes)
                if own is None:
                    continue
                views = {v: scores.tool(rec, y) for (w, v), rec in r.items() if w == u and v != "natural"}
                hidden, altered = [s for v, s in views.items() if outage(v)], [views[v] for v in ALTERED if v in views]
                if hidden:
                    own["outage_nll"], own["outage_mae_s"] = (float(np.mean([s[m] for s in hidden])) for m in ("nll", "mae_s"))
                    own["outage_rise_s"] = own["outage_mae_s"] - own["mae_s"]
                if altered:
                    own["altered_nll"] = float(np.mean([s["nll"] for s in altered]))
                    own["criterion"] = 0.5 * own["nll"] + 0.5 * own["altered_nll"]
                if (k, u) in gains:
                    f = scores.tool(r[u, "natural"], y, scores.filtered(gains)(k, u, r[u, "natural"]))
                    own.update({f"filtered_{m}": f[m] for m in ("mae_s", "near_over_s", "end_shift_p90_s") if m in f}, filter_gain=gains[k, u])
                own.update({f"mae_s|{v}": s["mae_s"] for v, s in views.items()})
                add(u, own)
    return {u: {k: float(np.mean(v)) for k, v in row.items()} for u, row in sorted(pool.items())}


def column(table, name):
    """{tool: number} of one measure, or None if a tool lacks it."""
    out = {u: r.get(name) for u, r in table.items()}
    return None if any(v is None for v in out.values()) or not out else out


def compare(a, b, names):
    """Paired differences a - b per measure; a measure one side lacks is reported as absent."""
    out = {}
    for n in names:
        x, z = column(a, n), column(b, n)
        out[n] = factorial.paired(x, z) if x and z else None
    return out


def screen(arm, parent):
    """The rules fixed in V21-F1. accuracy and robustness: did it pass; flags: what got worse."""
    m = lambda t, k: float(np.mean(list(column(t, k).values()))) if column(t, k) else None  # noqa: E731
    out, flags = {}, []
    ratio = lambda k: m(arm, k) / m(parent, k) - 1  # noqa: E731
    out["accuracy"] = bool(ratio("mae_s") <= -SCREEN["accuracy"])
    if m(arm, "outage_rise_s") is not None and m(parent, "outage_rise_s") is not None:
        rise = m(parent, "outage_rise_s")
        out["robustness"] = bool(m(parent, "outage_mae_s") - m(arm, "outage_mae_s") >= SCREEN["gain_s"]) if rise < SCREEN["small_rise_s"] else \
            bool(m(arm, "outage_rise_s") <= (1 - SCREEN["robustness"]) * rise)
    for k, limit in (("mae_s", SCREEN["worse"]), ("interval_score_s", SCREEN["worse"]), ("near_over_s", SCREEN["late"])):
        if m(arm, k) is not None and m(parent, k) and ratio(k) > limit:
            flags.append(f"{k} {ratio(k):+.1%}")
    return dict(out, flags=flags)


def factors(tables):
    """Main effects and interactions of all sixteen cells on every primary measure (all measures for all factors: a factor may
    act elsewhere than where it was meant to)."""
    out = {}
    for k in sorted({m for v in PRIMARY.values() for m in v} | {"nll", "interval_score_s", "criterion", "filtered_mae_s"}):
        columns = {n: column(tables[n], k) for n in factorial.CELLS.values()}
        out[k] = factorial.effects(columns) if all(columns.values()) else None
    return out


def finalists(tables):
    """`full`, the cell with the lowest criterion that raises no flag against `full`'s own parent f0000, and f0000."""
    ok = {n: np.mean(list(column(t, "criterion").values())) for n, t in tables.items() if n in factorial.CELLS.values() and n not in ("full", "f0000") and not screen(t, tables["f0000"])["flags"]}
    return ["full", *([min(ok, key=ok.get)] if ok else []), "f0000"]


# ---- files -----------------------------------------------------------------------------------------------------------
def load(arm, folds, rotations=4, seed=0, code=None, root=None):
    """{fold: [rows of its roles]} of a finished arm of the network. Refuses a fold with a missing role."""
    code, out = store.code() if code is None else code, {}
    for f in folds:
        paths = [runs.place(arm, seed, f, f"inner{k}", rotations, code, root) / "forecasts.npz" for k in range(rotations)]
        gone = [str(p) for p in paths if not (p.parent / "done.json").exists()]
        if gone:
            raise FileNotFoundError(f"{arm}: {len(gone)} roles of fold {f} are not finished")
        out[f] = [records.read(p)[1] for p in paths]
    return out


def control(name, folds, rotations=4, seed=0):
    """The same for a control of V21-K1 (body/kind) or a physical baseline of V21-B0 (ridge/..., age/...)."""
    from v21.evaluation import physical

    place = runs.home() / ("B0" if name in physical.ARMS else f"K1/{name.replace('/', '-')}/seed{seed}")
    out = physical.load(place, name, folds) if name in physical.ARMS else {f: [records.read(place / f"outer{f}-inner{k}.npz")[1] for k in range(rotations)] for f in folds}
    if set(out) != set(folds) or any(len(v) != rotations for v in out.values()):
        raise FileNotFoundError(f"{name}: not every role is there")
    return out


def truth(folds):
    """(remaining life {event: s}, wear {event: um}, classes) of every tool of the study. Reading it is a look at labels."""
    from v21.training import roles
    y = roles.outcomes(sorted({u for f in range(10) for u in roles.test_tools(f)}))
    return y.eligible, y.wear, y.classes


def table(name, folds, rotations=4, seed=0, code=None):
    """Measures of an arm or control, kept on disk beside the runs under the hash of the files they came from."""
    from v21.evaluation import physical
    from v21.training import arms

    network = name in arms.load()
    got = load(name, folds, rotations, seed, code) if network else control(name, folds, rotations, seed)
    seen = hashlib.sha256(json.dumps([name, sorted(folds), rotations, seed, [[sorted(map(str, r)) for r in v] for v in got.values()],
                                      [float(np.sum(next(iter(r.values()))["tau_s"])) for v in got.values() for r in v]]).encode())
    for v in got.values():
        for r in v:
            for key in sorted(r):
                for k in sorted(r[key]):
                    if r[key][k].dtype.kind == "f":
                        seen.update(np.ascontiguousarray(r[key][k]).tobytes())
    path = runs.home() / "scores" / f"{name.replace('/', '-')}-{seen.hexdigest()[:16]}.json"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(measures(got, *truth(folds))), encoding="utf8")
    return json.loads(path.read_text(encoding="utf8"))


SHOWN = ("mae_s", "filtered_mae_s", "nll", "altered_nll", "crps_s", "coverage90", "width90_s", "near_over_s", "outage_mae_s", "wear_next_um", "quiet_p90_s")


def line(name, t):
    out = []
    for k in SHOWN:
        c = column(t, k)
        v = None if c is None else np.mean(list(c.values()))
        out.append("     -" if v is None else f"{v:6.2f}" if abs(v) < 100 else f"{v:6.0f}")
    return f"{name:18s} {len(t):2d} " + " ".join(f"{v:>9s}" for v in out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="+")
    p.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--rotations", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    print(f"{'':18s}  n " + " ".join(f"{k[:9]:>9s}" for k in SHOWN))
    for n in a.names:
        print(line(n, table(n, a.folds, a.rotations, a.seed)), flush=True)


if __name__ == "__main__":
    main()
