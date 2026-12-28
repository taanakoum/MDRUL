"""What size and time buy: the scaling panel (V3 handbook 12, "Scaling").

For every arm: weights that learn, updates, hours and card memory from the reports of its finished runs, and seconds per packet where `deployment` has
timed them. Arms differ in how long they train, so the monitored score of every stage is also read at equal numbers of updates and
at equal time: the best value that each arm had reached when the quickest of them had finished. Times are compared on one kind of device only, and mean
something only where the workers of a card were equally many.

    python -m v3.evaluation.panel full m_64 m_128_3 m_256_4 m_linear m_mlp m_shuffled          (reads finished runs; writes panel.json in the results folder)"""
import json
import math

import data.source  # noqa: F401
import numpy as np

WAYS = dict(updates="updates", seconds="seconds")


def reached(history, key, limit):
    """The best accepted monitor value within `limit` updates or seconds; None if no epoch was judged by then."""
    got = [h["monitor"] for h in history if h.get("accepted", True) and h.get("monitor") is not None and math.isfinite(h["monitor"]) and h.get(key, 0) <= limit]
    return min(got) if got else None


def equal(reports, stage):
    """{way: {arm: monitor value}} of one stage. reports: {arm: training report of the same role}. The limit is the shortest training among the arms."""
    rows = {a: s[stage] for a, r in reports.items() if (s := stages(r)).get(stage, {}).get("history") and s[stage].get("monitor") is not None}
    if len(rows) < 2:
        return None
    out = {}
    for way, key in WAYS.items():
        limit = min(r["history"][-1].get(key, 0) for r in rows.values())
        out[way] = dict(limit=limit, arms={a: reached(r["history"], key, limit) for a, r in rows.items()})
    return out


def stages(report):
    """{stage: its training record}; P1 and P2 are kept inside the entry of P3."""
    out = {}
    for name, r in report.items():
        if isinstance(r, dict):
            out.update({name: r} if "history" in r else {k: v for k, v in r.items() if isinstance(v, dict) and "history" in v})
    return out


def size(report):
    """Updates, hours, largest memory and largest number of weights in one optimizer of one finished run."""
    rows = list(stages(report).values())
    return dict(updates=sum(r.get("updates", 0) for r in rows), hours=sum(r.get("seconds", 0) for r in rows) / 3600, peak_mb=max((r.get("peak_mb", 0) for r in rows), default=0),
                most_trained=max((r.get("trained", 0) for r in rows), default=0))


def main():
    from v3.training import tasks

    runs, root = tasks.asked(__doc__), tasks.home()
    reports, sizes, missing, device, timed = {}, {}, [], {}, {}
    for one in runs:
        out, role = tasks.folder(one, root), (one["seed"], one["fold"], one["role"])
        if not (out / "done.json").exists():
            missing.append(str(out))
            continue
        text = json.loads((out / "training.json").read_text(encoding="utf8"))
        reports.setdefault(role, {})[one["arm"]] = text
        device.setdefault(json.loads((out / "done.json").read_text(encoding="utf8")).get("device"), set()).add(one["arm"])
        row = size(text)
        sizes.setdefault(one["arm"], []).append(row)
        for path in sorted(out.glob("deployment-*.json")):                    # one file per kind of computer
            got = json.loads(path.read_text(encoding="utf8"))
            timed.setdefault(one["arm"], {})[path.stem.removeprefix("deployment-")] = dict(latency=got["latency"], weights=got["panel"]["total"], frozen=got["panel"]["frozen"])
    if missing:
        raise SystemExit(f"{len(missing)} runs are not finished, first {missing[0]}")
    table = {}
    for s in sorted({s for r in reports.values() for t in r.values() for s in stages(t)}):
        rows = [e for r in reports.values() if (e := equal(r, s))]
        for way in WAYS:
            for arm in sizes:
                got = [e[way]["arms"][arm] for e in rows if e[way]["arms"].get(arm) is not None]
                if got:
                    table.setdefault(s, {}).setdefault(way, {})[arm] = dict(monitor=float(np.mean(got)), roles=len(got))
    mean = {a: {k: float(np.mean([r[k] for r in v])) for k in ("updates", "hours", "peak_mb", "most_trained")} for a, v in sizes.items()}
    (root / "panel.json").write_text(json.dumps(dict(arms=mean, equal=table, packets=timed, devices={str(k): sorted(v) for k, v in device.items()}, runs=len(runs)), indent=1), encoding="utf8")
    print(f"{'arm':20s} {'updates':>9s} {'hours':>7s} {'card MB':>8s} {'weights':>10s}")
    for a, r in mean.items():
        print(f"{a:20s} {r['updates']:9.0f} {r['hours']:7.2f} {r['peak_mb']:8.0f} {r['most_trained']:10.0f}")
    if len(device) > 1:
        print("different devices:", {str(k): len(v) for k, v in device.items()}, "- hours are not comparable")


if __name__ == "__main__":
    main()
