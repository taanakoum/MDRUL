"""Scores of finished V3 runs from their files: every registered arm against its own parent, the sixteen cells, and each forecast beside its
neural and its physical half (V3 handbook 12). Tool first, then the mean over tools.

    python -m v3.evaluation.compare full strict --folds 0 1        exploratory look at inner scores, recorded in docs/V3_DATA_EXPOSURE.md

Arms are compared only within one dataset and endpoint (`v3.training.cohorts`). Every function that joins outcomes goes through `truth`, which writes a line into the exposure ledger before it returns them."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import data.source  # noqa: F401
import numpy as np
import torch

from objectives.survival import EXACT
from v21.evaluation import analysis, factorial, scores
from v21.evaluation import records as files
from v3.evaluation import limits, records
from v3.training import arms, cohorts, keys, tasks
from v3.uncertainty.calibrate import table_of

ROOT = Path(__file__).resolve().parents[2]
LEDGER = Path(os.environ.get("P14_LEDGER") or ROOT / "docs/V3_DATA_EXPOSURE.md")   # on a cluster beside the results; `registry unpack` brings the lines home
MEASURES = ("mae_s", "median_mae_s", "nll", "crps_s", "coverage90", "width90_s", "interval_score_s", "near_over_s", "brier300", "outage_nll", "outage_mae_s", "outage_rise_s", "altered_nll", "criterion",
            "filtered_mae_s", "wear_next_um", "early_nll", "quiet_p90_s", "end_shift_p90_s")
HALVES = ("N", "P", "A", "S")   # the neural branch, the physical one, cutting time alone, and the first crossing of simulated wear (undamaged streams only)
# three primary questions, fixed in advance (handbook 12.6); lower is better
PRIMARY = dict(robustness="outage_nll", steadiness="quiet_p90_s", early="early_nll")
GUARDS = dict(mae_s=0.02, near_over_s=0.05, interval_score_s=0.02)


def commit():
    from v21.training.runs import commit as now
    return now()


def exposed(what, ledger=LEDGER):
    """One line per look at outcomes, written before the look."""
    line = f"| {time.strftime('%Y-%m-%d %H:%M')} | {commit()} | {keys.code()[:12]} | {what} |\n"
    if not Path(ledger).exists():
        raise FileNotFoundError(f"{ledger} is missing: no look without a ledger")
    with Path(ledger).open("a", encoding="utf8", newline="\n") as f:
        f.write(line)


def truth(what, folds=None, cohort=(cohorts.MAIN, "released")):
    """(remaining life {event: s}, wear {event: um}, classes, {tool: life in seconds}) of every tool of a cohort. An endpoint known as an interval
    comes as `limits.Limits` in place of seconds, and the tools' ends as records."""
    exposed(what if cohort == (cohorts.MAIN, "released") else f"{' '.join(cohort)}: {what}")
    y = cohorts.outcomes(*cohort)
    if any(v[0] != EXACT for v in y.tails.values()):
        return limits.Limits(y.eligible, y.tails), y.wear, y.classes, y.tails
    return y.eligible, y.wear, y.classes, {u: float(v[1]) for u, v in y.tails.items()}


# ---- files ---------------------------------------------------------------------------------------------------------------------------------
def load(arm, folds, rotations=4, seed=0, root=None, code=None, role=None):
    """{fold: [stored rows of its roles]}. Refuses a fold with a missing role, and a file that is not the one its run recorded."""
    out = {}
    for f in folds:
        places = [tasks.folder(tasks.run_of(arm, seed, f, r, rotations), root, code) for r in ([role] if role else [f"inner{k}" for k in range(rotations)])]
        gone = [p for p in places if not (p / "done.json").exists()]
        if gone:
            raise FileNotFoundError(f"{arm} seed {seed} fold {f}: {len(gone)} roles are not finished, first {gone[0]}")
        rows = []
        for p in places:
            done = json.loads((p / "done.json").read_text(encoding="utf8"))
            if hashlib.sha256((p / "forecasts.npz").read_bytes()).hexdigest() != done["sha256"]:
                raise ValueError(f"{p}: the forecasts changed after they were written")
            rows.append(files.read(p / "forecasts.npz")[1])
        out[f] = rows
    return out


class OfAge:
    """The conditional lifetime law of V2.1 with the two tails that a table needs."""

    def __init__(self, law):
        self.law, self.shape = law, law.t.shape

    def __getitem__(self, index):
        return OfAge(self.law[index])

    def log_sf(self, r):
        return self.law.log_sf(r)

    def log_cdf(self, r):
        return torch.log(-torch.expm1(self.law.log_sf(r).clamp_max(-1e-300)))


def half(rows, which):
    """The same records as if only one branch had been published: the standalone neural forecast beside the integrated one, at every query."""
    out = {}
    for key, r in rows.items():
        if dict(P="p_mu", A="alone_mu", N="n_tail", S="s_log_mass")[which] not in r:
            return None
        own = {k: v for k, v in r.items() if k not in ("log_branch", "p_mu", "p_sd", "mean_s", "quantiles_s")}
        law = files.Remaining(*(torch.from_numpy(np.asarray(r[k], float)) for k in ("alone_mu", "alone_sd", "tau_s"))) if which == "A" else records.law(r, which)
        if which != "N":
            t = table_of(OfAge(law) if which == "A" else law)
            own.update(n_tail=t.tail.numpy(), n_turn=t.turn.numpy())
        own.update(mean_s=law.mean().numpy(), quantiles_s=law.quantile(torch.tensor(records.LEVELS, dtype=torch.float64)).numpy())
        out[key] = own
    return out


def measured(got, y, wear, classes=None, ends=None):
    """{"mix" | "N" | "P": {tool: {measure: number}}} of one arm, with what the law of past endpoints says."""
    score = (lambda g: limits.measures(g, y, wear)) if isinstance(y, limits.Limits) else lambda g: analysis.measures(g, y, wear, classes)  # noqa: E731
    out = dict(mix=score(got))
    for which in HALVES:
        each = {f: [half({k: v for k, v in r.items() if k[1] in (files.NAMES[:1] if which == "S" else files.NAMES)}, which) for r in rows] for f, rows in got.items()}
        if all(r is not None for rows in each.values() for r in rows):
            out[which] = score(each)
    for u, row in passed(got, ends or {}).items():
        out["mix"].get(u, {}).update(row)
    return out


def passed(got, ends):
    """{tool: how well the forecast knows that the endpoint lies behind}, at every pass end of the recording, also after the endpoint. False
    reassurance is the probability given to "still ahead" there. ends {tool: life in seconds, or the record of an interval}: a moment inside
    an interval lies on an unknown side and is left out."""
    pool = {}
    for rows in got.values():
        for r in rows:
            for (u, view), rec in r.items():
                part = records.endpoint(rec) if view == "natural" else None
                if part is not None and u in ends and len(rec["tau_s"]):
                    pi, (ahead, behind) = np.exp(part["log_pi"].numpy()), limits.sides(ends[u], rec["tau_s"])
                    told, row = ahead | behind, {}
                    if told.any():
                        row["behind_brier"] = float(((pi - behind) ** 2)[told].mean())
                    if behind.any():
                        row["false_reassurance"] = float((1 - pi[behind]).mean())
                    if ahead.any():
                        row["false_alarm"] = float(pi[ahead].mean())
                    pool.setdefault(u, []).append(row)
    return {u: {k: float(np.mean([r[k] for r in v if k in r])) for k in {k for r in v for k in r}} for u, v in pool.items()}


def table(arm, folds, known, rotations=4, seeds=(0,), root=None, code=None):
    """Measures of one arm, averaged over seeds inside every tool, kept on disk under the hash of the forecasts they came from."""
    root = tasks.home() if root is None else Path(root)
    sums = [json.loads((tasks.folder(tasks.run_of(arm, s, f, f"inner{k}", rotations), root, code) / "done.json").read_text(encoding="utf8"))["sha256"]
            for s in seeds for f in folds for k in range(rotations)]
    path = root / "scores" / f"{arm}-{hashlib.sha256(json.dumps(sums).encode()).hexdigest()[:16]}.json"
    if not path.exists():
        per_seed = [measured(load(arm, folds, rotations, s, root, code), *known) for s in seeds]
        out = {which: mean_of([p[which] for p in per_seed]) for which in per_seed[0]}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(out, seeds={str(s): p["mix"] for s, p in zip(seeds, per_seed)})), encoding="utf8")
    return json.loads(path.read_text(encoding="utf8"))


def prepare(names, folds=None, rotations=4, seeds=(0,), part=(0, 1), log=print):
    """Scores every arm whose runs are finished and keeps the tables; `part` (i, n) takes every n-th arm, for many processes. Prints no score.
    folds: of the main dataset; by default every fold of an arm's own one."""
    root, mine, seen, wanted = tasks.home(), sorted(names)[part[0]::part[1]], {}, folds
    for name in mine:
        cohort = cohorts.of(name)
        folds = [f for f in cohorts.FOLDS[cohort[0]] if wanted is None or f in wanted]
        gone = sum(not (tasks.folder(tasks.run_of(name, s, f, f"inner{k}", rotations), root) / "done.json").exists() for s in seeds for f in folds for k in range(rotations))
        if gone:
            log(f"{name}: {gone} runs are not finished")
            continue
        if cohort not in seen:
            seen[cohort] = truth(f"tables of inner scores of {len(mine)} arms, not shown; {rotations} rotations, seeds {list(seeds)}", folds, cohort)
        table(name, folds, seen[cohort], rotations, tuple(seeds), root)
        log(f"{name}: scored")


def mean_of(rows):
    """Seeds are repetitions inside a tool, never further tools."""
    return {u: {k: float(np.mean([r[u][k] for r in rows if k in r[u]])) for k in rows[0][u]} for u in rows[0]}


# ---- comparisons -------------------------------------------------------------------------------------------------------------------------------
def against_parent(tables, names=MEASURES):
    """{arm: paired differences to its registered parent}, with the screens of handbook 12.3, which need errors in seconds: None for a wear limit."""
    out = {}
    for arm, t in tables.items():
        parent = arms.row(arm)["parent"]
        if parent is None or parent not in tables:
            continue
        a, b = t["mix"], tables[parent]["mix"]
        known = analysis.column(a, "mae_s") and analysis.column(b, "mae_s")
        out[arm] = dict(parent=parent, differences=analysis.compare(a, b, names), screen=analysis.screen(a, b) if known else None)
    return out


def cells(tables, light=False):
    """Main effects and interactions of the sixteen cells: graph and usefulness, neural dynamics, splines, learned gain."""
    end = arms.LIGHT if light else ""
    names = {bits: ("full" if all(bits) else "n" + "".join(map(str, bits))) + end for bits in factorial.CELLS}
    if any(n not in tables for n in names.values()):
        return None
    out = {}
    for m in MEASURES:
        columns = {factorial.CELLS[bits]: analysis.column(tables[n]["mix"], m) for bits, n in names.items()}
        out[m] = factorial.effects(columns) if all(columns.values()) else None
    return out


def claims(new, old):
    """The three primary contrasts of one model against another with Holm's correction, and what they may not cost."""
    out, p = {}, {}
    for name, m in PRIMARY.items():
        a, b = analysis.column(new, m), analysis.column(old, m)
        if a and b:
            out[name] = dict(factorial.paired(a, b), measure=m, p=factorial.sign_flip([a[u] - b[u] for u in a]))
            p[name] = out[name]["p"]
    for name, v in factorial.holm(p).items():
        out[name]["p_holm"] = v
    guards = {}
    for m, limit in GUARDS.items():
        a, b = analysis.column(new, m), analysis.column(old, m)
        if a and b:
            rise = np.mean(list(a.values())) / np.mean(list(b.values())) - 1
            guards[m] = dict(change=float(rise), allowed=limit, kept=bool(rise <= limit))
    return dict(contrasts=out, guards=guards)


def line(name, t):
    got = analysis.line(name, t)
    return got


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("arms", nargs="+")
    p.add_argument("--folds", type=int, nargs="+")
    p.add_argument("--rotations", type=int, default=4, choices=(4, 9))
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--root", type=Path)
    p.add_argument("--code")
    a = p.parse_args()
    cohort = cohorts.shared(a.arms)
    a.folds = a.folds or list(cohorts.FOLDS[cohort[0]])
    known = truth(f"inner scores of {' '.join(a.arms)}; folds {a.folds}, {a.rotations} rotations, seeds {a.seeds}", a.folds, cohort)
    tables = {n: table(n, a.folds, known, a.rotations, tuple(a.seeds), a.root, a.code) for n in a.arms}
    print(f"{'':18s}  n " + " ".join(f"{k[:9]:>9s}" for k in analysis.SHOWN))
    for n, t in tables.items():
        for which in ("mix", *HALVES):
            if which in t:
                print(analysis.line(n if which == "mix" else f"  only {which}", t[which]))
    for n, c in against_parent(tables).items():
        d = c["differences"]["criterion"]
        if d is None:
            print(f"{n} against {c['parent']}: a tool lacks the criterion")
            continue
        print(f"{n} against {c['parent']}: criterion {d['mean']:+.3f} {np.round(d['ci95'], 3).tolist()}, better on {d['wins']} of {d['tools']} tools; {c['screen']}")


if __name__ == "__main__":
    main()


__all__ = ["against_parent", "cells", "claims", "half", "load", "measured", "passed", "scores", "table", "truth"]
