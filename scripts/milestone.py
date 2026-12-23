"""Guide 11.3, first executable milestone: registered A1 on one inner role, with one table per forecast.

  python -B scripts/milestone.py [ROLE]     reads the step 2 results, trains nothing; ROLE defaults to inner0

Writes docs/audit/step-02-milestone.csv (one row per forecast of the validation tools) and .json (counts, A1 against A0).
Outer-training tools only: no test tool is read.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import baseline  # noqa: E402

NATURAL = "physical/natural"
STAGES = 4


def readable(p):
    """Physical sources and ages of one delivered packet. A report counts under the recordings it was made from."""
    roots = {k for ids in p.ancestry.values() for k in ids}
    return dict(fresh="".join(k for k in "FIT" if k in p.readings), physical_sources=len(roots), interaction=int(p.interaction))


def rows(trace, prediction, constant, mean_life):
    """One row per forecast. Ages count from the capture of the newest delivered force recording or tool photo."""
    at, last, out = {e: i for i, e in enumerate(prediction["events"])}, {}, []
    for p in trace:
        for kind, r in p.readings.items():
            last[kind] = max(last.get(kind, -np.inf), r.capture)
        if not p.query:
            continue
        i = at[p.event]
        gamma = np.asarray(prediction["gamma"][i], float)
        mean = np.exp(np.asarray(prediction["mu"][i]) + np.asarray(prediction["sd"][i]) ** 2 / 2) * 100
        row = dict(event=p.event, tau_s=p.time, **readable(p))
        row.update({f"age_{n}_s": p.time - last[k] if k in last else None for k, n in (("F", "force"), ("I", "photo"))})
        row.update({f"state_{s}": gamma[s] for s in range(STAGES)})
        row.update({f"expert_{s}_s": mean[s] for s in range(STAGES)})
        row.update(a1_s=prediction["mean"][i], constant_s=constant, elapsed_life_s=max(0.0, mean_life - p.time),
                   truth_s=prediction["y"][i])
        out.append(row)
    if len(out) != len(at):
        raise ValueError("forecasts and replayed queries differ")
    return out


def errors(table, column):
    """{tool: mean absolute error} on eligible forecasts."""
    out = {}
    for u, t in table.items():
        ok = [r for r in t if r["truth_s"] is not None and r["truth_s"] > 0]
        out[u] = float(np.mean([abs(r[column] - r["truth_s"]) for r in ok]))
    return out


def main(role="inner0"):
    out = Path(baseline.local()["cache_root"]) / "runs/step02/wrapper"
    wp09 = baseline.connect(out)
    from wp05.pilot import suites
    from wp05.replay import View, replay

    fold, _, _, labels, events = baseline.inputs(wp09, "nonastreda", 0)
    results = {a: {r: json.loads(wp09.train.result_path("nonastreda", 0, a, 0, r).read_bytes())
                   for r in wp09.train.ROLES if r != "refit"} for a in ("A0", "A1")}
    x = results["A1"][role]
    if set(x["query_scope"]) & set(fold["test"]):
        raise ValueError("a test tool is in the table")
    y = [[labels[p.event] for p in replay(events[u], View("physical"))[0] if p.query and (labels.get(p.event) or 0) > 0]
         for u in x["fit_scope"]]
    constant = float(np.mean([np.mean(v) for v in y]))
    table = {u: rows(replay(events[u], View("physical"))[0], x["predictions"][u][NATURAL], constant, x["life_s"])
             for u in x["query_scope"]}
    for t in table.values():
        for r in t:  # the stored mean must follow from the stored weights and experts
            mix = sum(r[f"state_{s}"] * r[f"expert_{s}_s"] for s in range(STAGES))
            if abs(mix - r["a1_s"]) > 1e-6 * r["a1_s"]:
                raise ValueError(f"{r['event']}: mixture {mix} is not the forecast {r['a1_s']}")

    train = sorted(fold["train"])
    active = {name: sum(p.interaction for u in train for p in replay(events[u], view)[0])
              for name, view in suites(large=True)}
    gaps = {}  # equal-tool error of A0 and A1 per role: with no interaction they differ only in their random start
    for r in results["A1"]:
        for a in ("A0", "A1"):
            p = results[a][r]["predictions"]
            tools = [np.mean([abs(m - v) for m, v in zip(p[u][NATURAL]["mean"], p[u][NATURAL]["y"]) if v is not None and v > 0])
                     for u in p]
            gaps.setdefault(r, {})[a] = float(np.mean(tools))
    mean = {a: float(np.mean([g[a] for g in gaps.values()])) for a in ("A0", "A1")}
    report = dict(
        task=x["task"], weights_sha256=x["weights_sha256"], freeze_sha256=x["freeze_sha256"], fit_tools=x["fit_scope"],
        validation_tools=x["query_scope"], forecasts=sum(map(len, table.values())),
        eligible=sum(r["truth_s"] is not None and r["truth_s"] > 0 for t in table.values() for r in t),
        interactions_in_table=sum(r["interaction"] for t in table.values() for r in t),
        interactions_by_view=dict(views=len(active), nonzero={k: v for k, v in active.items() if v}),
        mae_s={c: errors(table, f"{c}_s") for c in ("a1", "constant", "elapsed_life")},
        a0_against_a1=dict(per_role_mae_s=gaps, mean_mae_s=mean, relative_gap=abs(mean["A0"] - mean["A1"]) / mean["A0"],
                           note="mean over 4 inner roles of outer fold 0, one seed"))
    flat = [dict(tool=u, **r) for u, t in table.items() for r in t]
    with (ROOT / "docs/audit/step-02-milestone.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, list(flat[0]), lineterminator="\n")
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in flat)
    (ROOT / "docs/audit/step-02-milestone.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
